#!/usr/bin/env python3
"""Install real build outputs into a clean prefix and check CPU deployment inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


IMPORT_CHECK = r'''
import importlib
import json
from pathlib import Path
import sys

share = Path(sys.argv[1]).resolve()
tools = share / 'tools/aot'
sys.path.insert(0, str(tools))
names = ('triton_compile_sidecar', 'triton_kernels', 'deep_gemm_kernels', 'humming_kernels',
         'extract_python_kernels', 'flashinfer_runtime', 'flashinfer_jit_modules',
         'flashinfer_globaltimer', 'tilelang_kernels', 'cute_dsl_kernels')
modules = {name: importlib.import_module(name) for name in names}
for name, module in modules.items():
    assert Path(module.__file__).resolve() == tools / (name + '.py'), name
sidecar = modules['triton_compile_sidecar']
assert sidecar.REPO == share
assert sidecar.MODULE_SPEC == share / 'kernels/specs/python_kernel_modules.json'
assert json.loads(sidecar.MODULE_SPEC.read_text())['modules']
assert modules['deep_gemm_kernels'].pinned_version()
assert modules['humming_kernels'].pinned_version()
for name in ('triton_kernels', 'deep_gemm_kernels', 'humming_kernels', 'flashinfer_runtime',
             'tilelang_kernels', 'cute_dsl_kernels'):
    spec = modules[name].SPEC.resolve()
    assert spec.is_relative_to(share), (name, spec)
    assert json.loads(spec.read_text()), name
assert sidecar.tool_digest(*(name + '.py' for name in names if name != 'triton_compile_sidecar'))
print('isolated installed imports/specs: ' + str(len(modules)))
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmake', required=True)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--registry-source', type=Path)
    parser.add_argument('--specs-dir', type=Path)
    parser.add_argument('--configuration', default='')
    parser.add_argument('--artifact-target', required=True)
    parser.add_argument('--registry-probe', type=Path, required=True)
    args = parser.parse_args()
    build, source = args.build_dir.resolve(), args.source_dir.resolve()
    packages = build / 'artifacts' / args.artifact_target
    manifests = sorted(packages.glob('*/manifest.json'))
    required = [args.registry_probe, build / 'qvac_grid_server', build / 'qvac_grid_rank_worker',
                build / 'libqvac_grid_libtorch_runtime.a']
    if not manifests or any(not path.is_file() for path in required):
        print('QVAC_GRID_TEST_SKIPPED: build server, real packages and install_registry_probe first')
        return 77

    # A named scratch directory inside this build; never use the OS temp default.
    scratch = build / 'scratch'
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='installed-layout-', dir=scratch) as tmp:
        root = Path(tmp)
        prefix = root / 'prefix with spaces'
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(('PYTHON', 'QVAC_GRID_')) and key != 'DESTDIR'}
        env['TMPDIR'] = str(root)
        for value in env.get('LD_LIBRARY_PATH', '').split(':'):
            if value:
                library_dir = Path(value).resolve()
                assert not library_dir.is_relative_to(source), 'source library path leaked'
                assert not library_dir.is_relative_to(build), 'build library path leaked'
        command = [args.cmake, '--install', str(build), '--prefix', str(prefix)]
        if args.configuration:
            command += ['--config', args.configuration]
        subprocess.run(command, env=env, check=True)
        share = prefix / 'share/qvac-grid'
        artifacts = prefix / 'lib/qvac-grid'
        catalog = source / "configs/model_defaults"
        for defaults in catalog.rglob("*.json"):
            assert sha(artifacts / "model_defaults" / defaults.relative_to(catalog)) == sha(defaults)
        registry = artifacts / 'registry/models.json'
        assert sha(registry) == sha(args.registry_source or source / 'registry/models.json')

        # No site packages, user site, cwd or PYTHONPATH can supply missing tools.
        subprocess.run([sys.executable, '-I', '-S', '-c', IMPORT_CHECK, str(share)],
                       cwd=root, env=env, check=True)
        for relative in ('bin/qvac_grid_server', 'bin/qvac_grid_rank_worker',
                         'lib/libqvac_grid_libtorch_runtime.a'):
            assert (prefix / relative).is_file(), relative
        # --help exits in argument parsing, before model/worker/CUDA initialization.
        # External pinned shared libraries remain a declared deployment input.
        help_result = subprocess.run([str(prefix / 'bin/qvac_grid_server'), '--help'],
                                     cwd=root, env=env, capture_output=True, text=True)
        assert help_result.returncode == 0, help_result.stdout + help_result.stderr
        assert '--artifacts' in help_result.stdout and '--model' in help_result.stdout
        assert '--disable-model-defaults' in help_result.stdout

        linked = subprocess.check_output(
            ['ldd', str(prefix / 'bin/qvac_grid_server')], cwd=root, env=env, text=True)
        assert not any(name in linked for name in ('libcurl.', 'libcrypto.', 'libssl.',
            'libgnutls.', 'libnettle.', 'libhogweed.', 'libmbedtls.', 'libwolfssl.', 'libs2n.')), linked

        inputs = [Path('LICENSE'), Path('NOTICE'),
                  Path('kernels/LICENSE_INVENTORY.md'), Path('kernels/THIRD_PARTY_NOTICES.md')]
        inputs += [path.relative_to(source) for path in (source / 'kernels/licenses').glob('*.txt')]
        specs = args.specs_dir or source / 'kernels/specs'
        for path in specs.glob('*.json'):
            assert sha(share / 'kernels/specs' / path.name) == sha(path), path.name
        inputs += [path.relative_to(source) for path in (source / 'kernels/build/python_kernels').rglob('*.py')]
        for relative in inputs:
            assert sha(share / relative) == sha(source / relative), str(relative)

        # Use the production C++ discovery function at all accepted installed roots.
        roots = [artifacts, artifacts / args.artifact_target]
        for manifest in manifests:
            relative = manifest.relative_to(packages)
            installed = artifacts / args.artifact_target / relative
            assert sha(installed) == sha(manifest), str(relative)
            roots.append(installed.parent)
        selected_revision = subprocess.check_output(
            [str(args.registry_probe.resolve()), "--revision"], text=True, env=env).strip()
        preparation_rejected = 0
        for artifact_root in roots:
            manifest = artifact_root / 'manifest.json'
            mismatch = (manifest.is_file() and
                json.loads(manifest.read_text())['upstream_sglang_commit'] != selected_revision)
            result = subprocess.run([str(args.registry_probe.resolve()), str(artifact_root), str(registry)],
                                    cwd=root, env=env, capture_output=True, text=True)
            if mismatch:
                # Package validation follows the selected build profile.
                # Production builds require a matching SGLang revision;
                # historical P packages are rejected.
                assert result.returncode != 0 and 'not compatible with the pinned runtime' in result.stderr, result
                preparation_rejected += 1
            else:
                assert result.returncode == 0, result.stdout + result.stderr
        print(json.dumps(dict(status='pass', isolated_imports=9, installed_server_help=True,
                              registry_roots=len(roots),
                              preparation_packages_rejected=preparation_rejected,
                              notices_specs_sources=len(inputs), manifests=len(manifests))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
