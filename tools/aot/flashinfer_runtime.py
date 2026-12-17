#!/usr/bin/env python3
"""Compile FlashInfer recipes into the runtime cache, never artifacts.

Executed only by the compile sidecar. A process/file lock and atomic
publication protect shared caches across ranks and servers. All source,
recipe, compiler and binary hashes are retained beside the compiled output.
"""
from __future__ import annotations
import kernel_specs

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

SPEC=kernel_specs.directory()/'flashinfer_jit_modules.json'
PACKAGE_TEMPLATES=Path(__file__).resolve().parents[2]/'kernels'/'packages'

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def source_inventory(source):
    # Generator templates, JSON settings and other text inputs are sources too.
    # Exclude only executable build outputs and Python bytecode, never limit
    # the list to CUDA/C++ extensions (FlashInfer also reads Jinja templates).
    outputs={'.pyc','.pyo','.so','.cubin','.fatbin','.o','.a'}
    return {str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix not in outputs}

def recipe(spec,operation,target):
    entries=[e for e in spec['modules'] if e['id']==operation and target in e['targets']]
    if len(entries)!=1 or target not in spec['cuda_architectures']:
        raise ValueError(f'no unique FlashInfer runtime recipe for {operation} on {target}')
    entry=entries[0]
    identity=dict(entry=entry,version=spec['flashinfer_version'],cuda_arch=spec['cuda_architectures'][target])
    if entry.get('recipe')=='globaltimer':
        identity['globaltimer_spec']=json.loads(SPEC.with_name('flashinfer_globaltimer.json').read_text())
    return entry,digest(identity)

def runtime_records(package,target):
    spec=json.loads(SPEC.read_text());rows=[]
    for e in spec['modules']:
        if kernel_specs.ships(e,package,target):
            _,key=recipe(spec,e['id'],target)
            rows.append(dict(operation=e['id'],recipe_sha256=key,abi_kind=e['abi_kind'],
                entrypoints=e['entrypoints'],selectors=e.get('selectors',{})))
    return rows

def verify_cached(path,key,entry):
    metadata=path/'module.json'
    if not metadata.exists():return None
    result=json.loads(metadata.read_text())
    binary=path/('module.cubin' if entry['abi_kind']=='cuda_driver' else 'module.so')
    if result.get('cache_key')!=key or not binary.is_file() or sha(binary)!=result.get('sha256'):
        raise RuntimeError(f'FlashInfer cache integrity failure: {path}; remove this cache entry and restart')
    if not set(entry['entrypoints'])<=set(result.get('symbols',[])):
        raise RuntimeError('FlashInfer cached module is missing required entrypoints')
    # A shared volume may be mounted at a different path in another container.
    # Resolve the verified local file; never load an absolute path from metadata.
    return dict(result,path=str(binary),cached=True,seconds=0.0)

def compiler(command):
    path=shutil.which(command)
    if not path:raise RuntimeError('FlashInfer runtime compiler not found: '+command)
    path=str(Path(path).resolve())
    return dict(path=path,sha256=sha(path),version=subprocess.check_output([path,'--version'],text=True).strip())

@contextlib.contextmanager
def build_workspace(root):
    with tempfile.TemporaryDirectory(prefix='.build-', dir=root) as staging:
        work = Path(staging)
        try:
            yield work
        finally:
            # FlashInfer opens a file handler when its JIT module is imported.
            # NFS retains an unlinked file until its last descriptor closes.
            core = sys.modules.get('flashinfer.jit.core')
            logger = getattr(core, 'logger', None)
            if logger is not None:
                for handler in list(logger.handlers):
                    if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).is_relative_to(work):
                        logger.removeHandler(handler)
                        handler.close()

def fetch_cubin(name,expected,cache):
    """Use FlashInfer's downloader; verify it independently, keep provenance."""
    relative=Path(name)
    if (not name or relative.is_absolute() or '..' in relative.parts or
            len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected)):
        raise ValueError('invalid FlashInfer cubin name or SHA-256')
    cache=Path(cache).resolve()
    if cache.is_relative_to(PACKAGE_TEMPLATES):
        raise ValueError('FlashInfer cubin cache must be outside the package templates')
    spec=json.loads(SPEC.read_text())
    if importlib.metadata.version('flashinfer-python')!=spec['flashinfer_version']:
        raise ValueError('FlashInfer cubin loader version differs from pinned recipe')
    root=cache/'flashinfer'/'cubins'
    root.mkdir(parents=True,exist_ok=True)
    path=root/(expected+'.cubin')
    with (root/(expected+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            if sha(path)!=expected:raise RuntimeError('FlashInfer cubin cache integrity failure: '+str(path))
            record=json.loads(path.with_suffix('.json').read_text())
            if (record.get('sha256')!=expected or record.get('flashinfer_version')!=spec['flashinfer_version'] or
                    len(record.get('loader_sha256',''))!=64):
                raise RuntimeError('FlashInfer cubin cache provenance failure: '+str(path))
            return dict(kernel=name,path=str(path),cached=True,seconds=0.0)
        started=time.monotonic()
        os.environ['FLASHINFER_WORKSPACE_BASE']=str(root/'workspace')
        from flashinfer.jit import cubin_loader
        data=cubin_loader.get_artifact(name,expected)
        if hashlib.sha256(data).hexdigest()!=expected:
            raise RuntimeError('FlashInfer downloaded cubin integrity failure: '+name)
        metadata=path.with_suffix('.json.tmp')
        metadata.write_text(json.dumps(dict(name=name,sha256=expected,
            flashinfer_version=spec['flashinfer_version'],loader_sha256=sha(cubin_loader.__file__)),indent=2)+'\n')
        os.replace(metadata,path.with_suffix('.json'))
        partial=path.with_suffix('.tmp');partial.write_bytes(data);os.replace(partial,path)
        return dict(kernel=name,path=str(path),cached=False,seconds=time.monotonic()-started)

def build(operation,arch,expected,cache):
    cache=Path(cache).resolve()
    if cache.is_relative_to(PACKAGE_TEMPLATES):
        raise ValueError('FlashInfer runtime cache must be outside the package templates (kernels/packages/)')
    started=time.monotonic();target='sm'+str(arch);spec=json.loads(SPEC.read_text())
    entry,recipe_hash=recipe(spec,operation,target)
    if expected!=recipe_hash:raise ValueError('FlashInfer recipe hash differs from manifest; regenerate package metadata')
    version=importlib.metadata.version('flashinfer-python')
    if version!=spec['flashinfer_version']:raise ValueError(f'FlashInfer {version} installed, runtime recipes require {spec["flashinfer_version"]}')
    source=Path(importlib.metadata.distribution('flashinfer-python').locate_file('flashinfer')).resolve()
    # Hash actual installed Python/CUDA/header sources, including vendored
    # CUTLASS/CCCL. A modified installation cannot reuse a version-only key.
    sources=source_inventory(source)
    nvcc_command=os.environ.get('CUDACXX') or (str(Path(os.environ['CUDA_HOME'])/'bin/nvcc') if os.environ.get('CUDA_HOME') else 'nvcc')
    nvcc=compiler(nvcc_command)
    cxx=compiler(os.environ.get('CXX','c++'))
    dependencies={name:importlib.metadata.version(name) for name in ('flashinfer-python','torch','apache-tvm-ffi','nvidia-cutlass-dsl')}
    material=dict(recipe_sha256=recipe_hash,target=target,sources=sources,nvcc=nvcc,cxx=cxx,
                  dependencies=dependencies,python=sys.version,tool_sha256=sha(__file__),
                  argument_tool_sha256=sha(Path(__file__).with_name("flashinfer_jit_modules.py")),
                  globaltimer_tool_sha256=sha(Path(__file__).with_name('flashinfer_globaltimer.py')),
                  environment={k:os.environ.get(k) for k in ('CUDA_HOME','CFLAGS','CXXFLAGS','LDFLAGS','NVCC_PREPEND_FLAGS','NVCC_APPEND_FLAGS')})
    key=digest(material);root=Path(cache).resolve()/'flashinfer';root.mkdir(parents=True,exist_ok=True)
    directory=root/key
    with (root/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        found=verify_cached(directory,key,entry)
        if found:return found
        directory.mkdir(exist_ok=True)
        with build_workspace(root) as work:
            os.environ['FLASHINFER_CUDA_ARCH_LIST']=spec['cuda_architectures'][target]
            os.environ['TORCH_CUDA_ARCH_LIST']=spec['cuda_architectures'][target]
            os.environ['FLASHINFER_WORKSPACE_BASE']=str(work/'workspace')
            os.environ['CUDA_HOME']=str(Path(nvcc['path']).parent.parent)
            os.environ['CUDACXX']=nvcc['path'];os.environ['CXX']=cxx['path']
            os.environ.setdefault('MAX_JOBS','8')
            if entry['abi_kind']=='cuda_driver':
                from flashinfer_globaltimer import extract
                timer=json.loads(SPEC.with_name('flashinfer_globaltimer.json').read_text())
                unit='#include <stdint.h>\nextern "C" {\n'+extract((source/'utils.py').read_text(),timer)+'\n}\n'
                cu=work/'timer.cu';cu.write_text(unit);binary=work/'module.cubin'
                command=[nvcc['path'],'--cubin','-O3','-arch=sm_'+spec['cuda_architectures'][target].replace('.',''),str(cu),'-o',str(binary)]
                subprocess.run(command,check=True,stdout=sys.stderr)
                symbols=entry['entrypoints'];build_info=dict(command=command,translation_unit_sha256=sha(cu))
            else:
                from flashinfer_jit_modules import argument
                generator=entry['generator'];module=importlib.import_module(generator['module'])
                jit=getattr(module,generator['function'])(*[argument(x) for x in generator.get('args',[])],**{k:argument(v) for k,v in generator.get('kwargs',{}).items()})
                if jit.name!=entry['jit_name']:raise ValueError('FlashInfer generator name differs from recipe')
                jit.build(verbose=False);binary=Path(jit.get_library_path())
                nm=subprocess.check_output(['nm','-D','--defined-only',str(binary)],text=True)
                symbols=sorted({line.split()[-1] for line in nm.splitlines() if line.split() and line.split()[-1].startswith('__tvm_ffi_')})
                if not set(entry['entrypoints'])<=set(symbols):raise RuntimeError('FlashInfer build is missing required entrypoints')
                build_info=dict(ninja=Path(jit.ninja_path).read_text(),generated_sources={str(p):sha(p) for p in jit.sources})
            destination=directory/('module.cubin' if entry['abi_kind']=='cuda_driver' else 'module.so')
            result=dict(kernel=operation,operation=operation,abi_kind=entry['abi_kind'],recipe_sha256=recipe_hash,
                cache_key=key,path=str(destination),sha256=sha(binary),symbols=symbols,
                provenance=material,build=build_info,cached=False,seconds=time.monotonic()-started)
            shutil.copyfile(binary,directory/'module.tmp');os.replace(directory/'module.tmp',destination)
            temporary=directory/'module.json.tmp';temporary.write_text(json.dumps(result,indent=2)+'\n');os.replace(temporary,directory/'module.json')
            return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--operation');p.add_argument('--arch',type=int)
    p.add_argument('--recipe-sha256');p.add_argument('--cache-dir',type=Path,required=True)
    p.add_argument('--cubin-name');p.add_argument('--cubin-sha256');a=p.parse_args()
    # FlashInfer generators may print; stdout is reserved for the sidecar reply.
    with contextlib.redirect_stdout(sys.stderr):
        if a.cubin_name is not None:result=fetch_cubin(a.cubin_name,a.cubin_sha256 or '',a.cache_dir)
        elif a.operation and a.arch and a.recipe_sha256:result=build(a.operation,a.arch,a.recipe_sha256,a.cache_dir)
        else:p.error('require an operation/arch/recipe hash or cubin name/hash')
    print(json.dumps(result))
if __name__=='__main__':main()
