#!/usr/bin/env python3
"""Inventory native callers, recipe sources, C10 schemas and DSO exports.

Run --installed separately in each oracle environment (no CUDA execution),
then --repo with --upstream and optionally --built for the AOT export check.
The report records changed/missing APIs; it does not rewrite serving callers.
"""
import argparse
import ast
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exports(path):
    text = subprocess.check_output(['nm', '-D', '--defined-only', str(path)], text=True)
    return sorted({line.split()[-1] for line in text.splitlines() if line.split()})


def cuda_signatures(source):
    """Record kernel template/parameter declarations without compiling or importing."""
    # Sources place this attribute both before and after `void`.
    source = re.sub(r'__launch_bounds__\([^)]*\)', '', source)
    signatures = {}
    pattern = r'\bCUTLASS_GLOBAL\b(?:(?!\{).)*?\bvoid\s+(\w+)\s*\((.*?)\)\s*\{'
    for match in re.finditer(pattern, source, re.S):
        start = source.rfind('template', 0, match.start())
        declaration = source[max(0, start):match.end()-1]
        declaration = re.sub(r'//[^\n]*|/\*.*?\*/', '', declaration, flags=re.S)
        signatures[match[1]] = ' '.join(declaration.split())
    return signatures


def installed():
    import torch
    import torch.distributed._symmetric_memory  # Registers symm_mem schemas, no CUDA execution.
    libraries = []
    headers = {}
    templates = {}
    for name in ('sglang-kernel', 'sgl-fa3', 'sgl-flash-mla', 'sgl-deep-gemm', 'humming-kernels'):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        for file in dist.files or []:
            rel = str(file)
            if Path(rel).suffix in ('.h', '.hpp', '.cuh', '.cu'):
                path = Path(dist.locate_file(file))
                headers[name + '/' + rel] = sha(path)
                if name == 'sgl-deep-gemm' and '/include/deep_gemm/' in rel:
                    for function, declaration in cuda_signatures(path.read_text()).items():
                        templates[rel + '::' + function] = declaration
            if not rel.endswith('.so'):
                continue
            path = Path(dist.locate_file(file))
            symbols = exports(path)
            load = ('sm90/common_ops' in rel or 'sgl_kernel/flash_ops' in rel
                    or 'sgl_fa3/_C.' in rel or 'flash_mla/_C_legacy.' in rel)
            if load:
                torch.ops.load_library(str(path))
            libraries.append(dict(distribution=name, version=dist.version, file=rel,
                                  sha256=sha(path), loaded=load, exports=symbols))
    schemas = {x.name: str(x) for x in torch._C._jit_get_all_schemas()
               if x.name.startswith(('sgl_kernel::', 'sgl_fa3::', 'flash_mla_legacy::', 'symm_mem::'))}
    return dict(libraries=libraries, schemas=schemas, header_sha256=headers,
                deep_gemm_templates=templates)


def python_signatures(upstream, spec):
    result = {}
    for entry in spec['modules']:
        path = upstream/'python'/Path(*entry['module'].split('.')).with_suffix('.py')
        definitions = {node.name: node for node in ast.walk(ast.parse(path.read_text()))
                       if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))} if path.exists() else {}
        for name in entry['kernels']:
            node = definitions.get(name)
            result[entry['module'] + '.' + name] = ast.unparse(node.args) if node else None
    return result


def census(repo, upstream, specs, built=None, reference=None):
    import extract_python_kernels
    callers = {}
    dynamic = {}
    deep_gemm = {}
    callsites = {}
    for source in sorted((repo / 'src').rglob('*.cpp')):
        text = source.read_text()
        for op in re.findall(r'findSchemaOrThrow\(\s*"([^"]+)"', text):
            callers.setdefault(op, []).append(str(source.relative_to(repo)))
        names = re.findall(r'\b(?:GetFunction|launch_triton|symbol|dlsym)\([^;]*?"([A-Za-z_][\w:]*)"', text)
        if names:
            dynamic[str(source.relative_to(repo))] = sorted(set(names))
        headers = re.findall(r'"(deep_gemm/(?:impls|scheduler)/[^"\n]+\.cuh)"', text)
        if headers:
            deep_gemm[str(source.relative_to(repo))] = sorted(set(headers))
        # Retain dynamic expressions too, so data-driven or templated calls
        # cannot disappear from a literal-name-only census.
        calls = [dict(line=text.count('\n', 0, m.start())+1,
                      expression=' '.join(text[m.start():text.find(';', m.start())+1].split()))
                 for m in re.finditer(r'\b(?:GetFunction|launch_triton|symbol|dlsym|tvm_function|'
                                      r'cute_dsl_function|tilelang_cubin|deep_gemm_cubin|compiled_cubin)\(', text)]
        if calls:
            callsites[str(source.relative_to(repo))] = calls
    modules = json.loads((specs / 'tvm_ffi_modules.json').read_text())['modules']
    tvm = []
    for entry in modules:
        root = entry.get('source_root', 'jit/csrc')
        base = repo / root.removeprefix('qvac_grid:') if root.startswith('qvac_grid:') else upstream / 'python/sglang/kernels' / root
        sources = [base / x for x in entry['cuda_files']]
        record = dict(id=entry['id'], targets=entry['targets'], wrappers=entry['wrappers'],
                      source_exports=entry.get('source_exports', []),
                      sources={str(x): sha(x) if x.exists() else None for x in sources})
        if built:
            record['built'] = []
            for path in built.glob(entry['output'] + '_*.so'):
                symbols = exports(path)
                wanted = ['__tvm_ffi_' + x for x in
                          [w[0] for w in entry['wrappers']] + entry.get('source_exports', [])]
                record['built'].append(dict(file=path.name, sha256=sha(path),
                                            exports=symbols, missing=sorted(set(wanted)-set(symbols))))
        tvm.append(record)
    spec = json.loads((specs / 'python_kernel_modules.json').read_text())
    extractor = extract_python_kernels.Extractor(upstream, spec)
    for entry in spec['modules']:
        extractor.request(entry['module'], entry['kernels'])
    closure = {str(m.path.relative_to(upstream)): sha(m.path) for m in extractor.modules.values()}
    result = dict(dispatcher_callers=callers, dynamic_callers=dynamic, tvm_ffi=tvm, python_source_closure=closure,
                  native_callsites=callsites,
                  python_signatures=python_signatures(upstream, spec), deep_gemm_callers=deep_gemm,
                  specs={x.name: sha(x) for x in specs.glob('*.json')})
    # Include the old names as well: deletion is an ABI change too.
    if reference:
        reference_spec = json.loads((repo/'kernels/specs/python_kernel_modules.json').read_text())
        old = python_signatures(reference, reference_spec)
        target_old = python_signatures(upstream, reference_spec)
        result['python_abi_changes'] = {name: dict(reference=args, target=target_old[name])
                                        for name, args in old.items() if args != target_old[name]}
    result['runtime_recipes'] = {name: json.loads((specs/name).read_text()) for name in
        ('flashinfer_jit_modules.json', 'cute_dsl_kernels.json')}
    result['package_entrypoints'] = {str(path.relative_to(repo)): [
        {key: record[key] for key in ('file', 'symbol', 'entrypoints', 'abi_kind') if key in record}
        for record in json.loads(path.read_text())['kernels']]
        for path in sorted((repo/'kernels/packages').glob('*/*/manifest.json'))}
    if built:
        import torch
        c10 = []
        for path in sorted(built.glob('lib*.so')):
            if path.name.startswith(('libsgl_kernel_common_ops_', 'libsgl_fa3_', 'libqvac_grid_flashmla_')):
                torch.ops.load_library(str(path))
                c10.append(dict(file=path.name, sha256=sha(path), exports=exports(path)))
        result['built_c10'] = c10
        result['schemas'] = {x.name: str(x) for x in torch._C._jit_get_all_schemas()
                             if x.name.startswith(('sgl_kernel::', 'sgl_fa3::', 'flash_mla_legacy::'))}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--installed', action='store_true')
    p.add_argument('--repo', type=Path)
    p.add_argument('--upstream', type=Path)
    p.add_argument('--specs', type=Path)
    p.add_argument('--built', type=Path)
    p.add_argument('--reference-upstream', type=Path)
    a = p.parse_args()
    report = installed() if a.installed else census(a.repo, a.upstream, a.specs, a.built, a.reference_upstream)
    print(json.dumps(report, indent=2, sort_keys=True))
    if a.built:
        missing = [r['id'] for r in report['tvm_ffi'] if a.built.name in r['targets']
                   and (not r['built'] or any(b['missing'] for b in r['built']))]
        if missing:
            raise SystemExit('missing compiled exports: ' + ', '.join(missing))
        libraries = json.loads((a.specs/'c10_libraries.json').read_text())['libraries']
        wanted = {op for e in libraries if a.built.name in e['targets'] for op in e['entrypoints']}
        wanted.update(op for op in report['dispatcher_callers'] if op.startswith('flash_mla_legacy::'))
        if absent := wanted - report['schemas'].keys():
            raise SystemExit('missing compiled C10 schemas: ' + ', '.join(sorted(absent)))
