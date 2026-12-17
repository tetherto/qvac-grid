#!/usr/bin/env python3
"""Materialize opt-in target recipe data, preserving old reference provenance."""
import argparse
import hashlib
import json
import kernel_specs
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def additional_modules(profile):
    from target_tiny_gemm import modules
    from target_moe_finalize import modules as finalize_modules
    from target_route_warp import modules as router_modules
    return (profile.get('additional_tvm_modules', []) + modules(profile.get('tiny_gemm_shapes', [])) +
            finalize_modules(profile.get('moe_finalize')) + router_modules(profile.get('route_warp_shapes', [])))


def write_changed(path, content):
    if not path.exists() or path.read_bytes() != content:
        path.write_bytes(content)


def materialize(profile_path, output, base=None):
    base = base or REPO / 'kernels/specs'
    profile = json.loads(profile_path.read_text())
    output = output.resolve()
    if output == base.resolve():
        raise ValueError('target specs must be separate from production specs')
    output.mkdir(parents=True, exist_ok=True)
    pins = profile['dependencies']

    def update(value):
        if isinstance(value, list):
            return [update(x) for x in value]
        if not isinstance(value, dict):
            return value
        result = {k: update(v) for k, v in value.items()}
        if 'dependencies' in result:
            result['dependencies'].update({k: v for k, v in pins.items() if k in result['dependencies']})
        for key, name in [('flashinfer_version', 'flashinfer-python'),
                          ('sgl_deep_gemm_version', 'sgl-deep-gemm')]:
            if key in result:
                result[key] = pins[name]
        return result

    hashes = {}
    for source in sorted(base.glob('*.json')):
        if source.name.startswith('.'):
            continue
        original = json.loads(source.read_text())
        if original.get('recipe_source_revision') == profile['upstream_revision']:
            # Already promoted recipes are copied without applying the migration twice.
            content = source.read_bytes()
            write_changed(output / source.name, content)
            hashes[source.name] = hashlib.sha256(content).hexdigest()
            continue
        data = update(original)
        if source.name == 'c10_libraries.json':
            for entry in data['libraries']:
                entry.update(profile['c10_libraries'].get(entry['id'], {}))
        if source.name == 'python_kernel_modules.json':
            for entry in data['modules']:
                if entry['module'] in profile.get('python_modules', {}):
                    entry['kernels'] = profile['python_modules'][entry['module']]
            data['modules'].extend(profile.get('additional_python_modules', []))
        if source.name == 'tvm_ffi_modules.json':
            data['modules'] = [e for e in data['modules'] if e['id'] not in profile.get('deferred_tvm_modules', {})]
            for entry in data['modules']:
                entry.update(profile.get('tvm_modules', {}).get(entry['id'], {}))
            data['modules'].extend(additional_modules(profile))
            ids = [entry['id'] for entry in data['modules']]
            if len(ids) != len(set(ids)):
                raise ValueError('duplicate target TVM module ID')
            data['deferred_modules'] = profile.get('deferred_tvm_modules', {})
        if source.name == 'flashinfer_jit_modules.json':
            for entry in data['modules']:
                entry.update(profile.get('flashinfer_modules', {}).get(entry['id'], {}))
        data['recipe_source_revision'] = profile['upstream_revision']
        # Existing capture records are evidence about P, never a qualification
        # of the new recipe source revision.
        data['reference_revision'] = profile['reference_revision']
        data['preparation_only'] = True
        content = (json.dumps(data, indent=2) + '\n').encode()
        write_changed(output / source.name, content)
        hashes[source.name] = hashlib.sha256(content).hexdigest()
    receipt = dict(profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
                   upstream_revision=profile['upstream_revision'], recipes=hashes,
                   abi_handoffs={**profile.get('abi_handoffs', {}), **profile.get('schema_changes', {}),
                                 **profile.get('runtime_abi_handoffs', {}), **profile.get('deferred_tvm_modules', {})})
    write_changed(output / 'target-profile.json', (json.dumps(receipt, indent=2) + '\n').encode())
    return receipt


def restamp_package_data(profile, package, dest, data):
    """Stamp retained or replaced package data with the target revision."""
    for name, change in profile.get('package_data', {}).get(package, {}).items():
        record = next(r for r in data['data_files'] if r['name'] == name)
        path = dest / record['file']
        if 'replace' in change:
            value = dict(change['replace'])
            content = (json.dumps(value, sort_keys=True) + '\n').encode()
        else:
            if not change.get('restamp'):
                raise ValueError(f'{package}/{name}: package_data needs restamp or replace')
            value = json.loads(path.read_text())
            if value.get('upstream_commit') != profile['reference_revision']:
                raise ValueError(f'{package}/{name} is not stamped with the reference revision')
            value['upstream_commit'] = profile['upstream_revision']
            content = (json.dumps(value, separators=(',', ':')) + '\n').encode()
        if value.get('upstream_commit') != profile['upstream_revision']:
            raise ValueError(f'{package}/{name} must be stamped with the target revision')
        write_changed(path, content)
        record.update(sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def packages(profile_path, specs, target, output):
    """Build-only templates; captured P tuning/reference data keeps its stamp."""
    import flashinfer_runtime
    if output.resolve().is_relative_to((REPO / 'kernels/packages').resolve()):
        raise ValueError('target templates must be separate from production packages')
    profile = json.loads(profile_path.read_text())
    flashinfer_runtime.SPEC = specs / 'flashinfer_jit_modules.json'
    for template in (REPO / 'kernels/packages' / target).iterdir():
        if not (template / 'manifest.json').exists():
            continue
        dest = output / template.name
        shutil.copytree(template, dest, dirs_exist_ok=True)
        path = dest / 'manifest.json'
        data = json.loads(path.read_text())
        if data['upstream_sglang_commit'] == profile['upstream_revision']:
            # Production templates already contain the target ABI and measured data.
            continue
        data['upstream_sglang_commit'] = profile['upstream_revision']
        data['reference_revision'] = profile['reference_revision']
        data['preparation_only'] = True
        data['pending_abi_migration'] = profile.get('deferred_tvm_modules', {})
        if profile.get('triton_call_abis'):
            content = (json.dumps(profile['triton_call_abis'], sort_keys=True) + '\n').encode()
            write_changed(dest/'triton_call_abis.json', content)
            data.setdefault('data_files', []).append(dict(name='triton_call_abis',
                file='triton_call_abis.json', sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)))
        base_modules = json.loads((REPO/'kernels/specs/tvm_ffi_modules.json').read_text())['modules']
        deferred = profile.get('deferred_tvm_modules', {})
        deferred_files = {e['output'] + '_' for e in base_modules if e['id'] in deferred}
        # Deferred modules missing from the specs keep their default record
        # name, libqvac_grid_jit_<id>_<arch_tag>.so.
        data['kernels'] = [r for r in data['kernels'] if not any(r['file'].startswith(x) for x in deferred_files)
                           and r['file'].removeprefix('libqvac_grid_jit_').rsplit('_', 1)[0] not in deferred]
        data['flashinfer_modules'] = flashinfer_runtime.runtime_records(template.name, target)
        for record in data['kernels']:
            # Existing template records retain their legacy operation names.
            # Bind target call metadata without changing production templates.
            operation = record['semantic_operation'].removeprefix('sgl_kernel_jit_')
            selectors = profile.get('tvm_modules', {}).get(operation, {}).get('selectors', {})
            record['selectors'].update(selectors)
            if record['file'].startswith('libsgl_kernel_flash_ops_'):
                record['file'] = record['file'].replace('libsgl_kernel_flash_ops_', 'libsgl_fa3_')
                record['semantic_operation'] = 'sgl_fa3_fwd'
                record['symbol'] = profile['abi_handoffs'].get(record['symbol'], record['symbol'])
                record['entrypoints'] = [profile['abi_handoffs'].get(x, x) for x in record['entrypoints']]
                record['selectors']['library'] = 'sgl_fa3'
        restamp_package_data(profile, template.name, dest, data)
        # Every TVM-FFI module the target specs assign to this package and
        # target that the template does not list was added after the
        # template's revision and has no qualified binary. These are build
        # templates: build_package replaces the sentinel digest/size from the
        # actual AOT output and its verified compiler/source provenance.
        listed = {r['file'] for r in data['kernels']}
        for entry in json.loads((specs / 'tvm_ffi_modules.json').read_text())['modules']:
            file = f"{entry['output']}_{target}a.so"
            if not kernel_specs.ships(entry, template.name, target) or file in listed:
                continue
            exports = ['__tvm_ffi_' + w[0] for w in entry['wrappers']] + [
                '__tvm_ffi_' + name for name in entry.get('source_exports', [])]
            selectors = dict(entry.get('selectors', {}), abi_family='tvm_ffi')
            if entry.get('tp_independent'):
                selectors['tp_independent'] = 'true'
            data['kernels'].append(dict(
                file=file, sha256='0' * 64, bytes=0,
                semantic_operation=entry['id'], architecture=data['architectures'][0],
                sm_target=target, dtype='any',
                tensor_parallel_size=data['kernels'][0]['tensor_parallel_size'], forward_mode='any',
                selectors=selectors,
                abi_kind='tvm_ffi_safe_call', symbol=exports[0], entrypoints=exports,
                argument_layout=['tvm_ffi_packed'], grid_rule='module', block_rule='module',
                workspace_rule='caller', instantiation_arguments=[],
                threads_per_block=0, cluster_size=1))
        path.write_text(json.dumps(data, indent=2) + '\n')


def registry(profile_path, upstream, output):
    """Refresh source provenance for existing registrations only, in isolation."""
    if output.resolve().is_relative_to((REPO/'registry').resolve()):
        raise ValueError('target registry must be separate from production registry')
    profile = json.loads(profile_path.read_text())
    data = json.loads((REPO / 'registry/models.json').read_text())
    for entry in data['entries']:
        path = upstream/'python'/Path(*entry['upstream_module'].split('.')).with_suffix('.py')
        entry['source_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    data.update(upstream_commit=profile['upstream_revision'],
        upstream_version='source-' + profile['upstream_revision'][:9],
        reference_revision=profile['reference_revision'], preparation_only=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_changed(output, (json.dumps(data, indent=2, sort_keys=True)+'\n').encode())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--package-target')
    p.add_argument('--packages-output', type=Path)
    p.add_argument('--registry-output', type=Path)
    p.add_argument('--upstream-source', type=Path)
    a = p.parse_args()
    print(json.dumps(materialize(a.profile, a.output), sort_keys=True))
    if a.package_target:
        if not a.packages_output:
            p.error('--package-target requires --packages-output')
        packages(a.profile, a.output, a.package_target, a.packages_output)
    if a.registry_output:
        if not a.upstream_source:
            p.error('--registry-output requires --upstream-source')
        registry(a.profile, a.upstream_source, a.registry_output)
