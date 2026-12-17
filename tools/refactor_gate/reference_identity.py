#!/usr/bin/env python3
"""Content identity for an SGLang oracle; works with Git and verified archives."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def validate_collective_reference(run):
    """Reject an oracle that silently changed its requested collective path."""
    log = Path(run)/'upstream/server.log'
    if not log.is_file():
        raise ValueError('missing upstream collective startup log: ' + str(log))
    failures = ('Setup Custom allreduce failed',
                'Failed to initialize FlashInfer workspace')
    for line in log.read_text(errors='replace').splitlines():
        if any(marker in line for marker in failures):
            raise ValueError('upstream collective initialization failed: ' + line.strip())


def compiler_identity(command, env):
    path = shutil.which(str(command), path=env.get('PATH'))
    if not path:
        raise ValueError('reference compiler not found: ' + str(command))
    path = Path(path).resolve()
    return dict(sha256=file_hash(path),
                version=subprocess.check_output([str(path), '--version'], text=True, env=env).strip())


def source_identity(root, revision, manifest=None):
    root = Path(root).resolve()
    if manifest:
        entries = Path(manifest).read_text().splitlines()
    else:
        head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        if head != revision:
            raise ValueError('upstream checkout revision differs from requested revision')
        entries = subprocess.check_output(['git', '-C', str(root), 'ls-tree', '-r', revision], text=True).splitlines()
    records = []
    for entry in entries:
        metadata, rel = entry.split('\t', 1)
        mode, kind, blob = metadata.split()
        path = root / rel
        if Path(rel).is_absolute() or '..' in Path(rel).parts:
            raise ValueError('unsafe source manifest path')
        if kind == 'commit':  # A submodule's content has its own distribution identity.
            records.append([rel, mode, blob])
            continue
        data = os.readlink(path).encode() if mode == '120000' else path.read_bytes()
        actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if actual != blob:
            raise ValueError('upstream source blob differs: ' + rel)
        records.append([rel, mode, actual])
    if not records:
        raise ValueError('empty upstream source manifest')
    return dict(revision=revision, tree_sha256=digest(sorted(records)), files=len(records))


def installed_identity():
    # Hash actual files, not just RECORD's advertised hashes: edits to a wheel
    # without a version bump must invalidate an oracle. Other distributions
    # contribute their complete metadata/RECORD and resolved versions.
    native = {'torch', 'triton', 'tilelang', 'nvidia-cutlass-dsl', 'flashinfer-python',
              'sgl-deep-gemm', 'sgl-flash-mla', 'sgl-fa3', 'sglang-kernel',
              'apache-tvm-ffi', 'humming-kernels', 'xgrammar', 'flash-attn-4'}
    packages = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata['Name'].lower().replace('_', '-')
        files = []
        for f in dist.files or []:
            if name in native and not str(f).endswith(('.pyc', '.pyo')):
                p = Path(dist.locate_file(f))
                if p.is_file():
                    files.append([str(f), file_hash(p)])
        packages[name] = dict(version=dist.version, files_sha256=digest(sorted(files)),
                              metadata_sha256=digest([dist.read_text(n) for n in
                                  ('METADATA', 'RECORD', 'direct_url.json')]))
    spec = importlib.util.find_spec('sglang')
    if not spec or not spec.origin:
        raise ValueError('upstream environment has no sglang package')
    root = Path(spec.origin).resolve().parent
    editable = [[str(p.relative_to(root)), file_hash(p)] for p in sorted(root.rglob('*'))
                if p.is_file() and p.suffix in ('.py', '.so', '.json', '.jinja', '.jinja2')]
    return dict(python=sys.version, platform=platform.platform(), packages=packages,
                editable_sha256=digest(editable), sglang_path=str(Path(spec.origin).resolve()))


def collect(python, source, revision, manifest=None, env=None):
    source = Path(source).resolve()
    tree = source_identity(source, revision, manifest)
    installed = json.loads(subprocess.check_output(
        [str(python), str(Path(__file__).resolve()), '--installed'], text=True, env=env))
    if Path(installed.pop('sglang_path')) != source / 'python/sglang/__init__.py':
        raise ValueError('installed upstream environment points at another source tree')
    identity = dict(schema_version=1, source=tree, installed=installed)
    environment = os.environ if env is None else env
    identity['driver'] = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,compute_cap,driver_version', '--format=csv,noheader'],
        text=True, env=env).strip()
    nvcc = environment.get('CUDACXX') or str(Path(environment.get('CUDA_HOME', '/usr/local/cuda'))/'bin/nvcc')
    ptxas = environment.get('TRITON_PTXAS_BLACKWELL_PATH') or environment.get('TRITON_PTXAS_PATH') or str(Path(nvcc).parent/'ptxas')
    for name, command in [('nvcc', nvcc), ('ptxas', ptxas), ('cxx', environment.get('CXX', 'c++'))]:
        identity[name] = compiler_identity(command, environment)
    identity['environment'] = {k: v for k, v in (os.environ if env is None else env).items()
                               if k.startswith(('SGLANG_', 'NCCL_', 'CUBLAS_', 'CUDNN_', 'TRITON_',
                                                'TORCH_', 'FLASHINFER_', 'DEEP_GEMM_', 'JIT_'))
                               or k in ('CUDA_HOME', 'CUDA_PATH', 'CUDACXX', 'CXX', 'LD_LIBRARY_PATH', 'LD_PRELOAD')}
    return identity


def cache_key(identity, workload):
    return digest(dict(reference=identity, workload=workload))[:32]


def leased_devices(gpus, environment, inventory=None):
    """Select claimed physical IDs within gpu-run's existing lease by UUID."""
    if 'CUDA_VISIBLE_DEVICES' not in environment:
        return ','.join(map(str, gpus))
    if inventory is None:
        inventory = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
    physical = dict(line.strip().split(', ', 1) for line in inventory.splitlines() if line.strip())
    lease = environment['CUDA_VISIBLE_DEVICES'].split(',')
    selected = []
    for gpu in gpus:
        uuid = physical.get(str(gpu))
        if not uuid or not any(token == str(gpu) or uuid.startswith(token) for token in lease if token):
            raise ValueError(f'claimed GPU {gpu} is outside the inherited gpu-run lease')
        selected.append(uuid)
    return ','.join(selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--installed', action='store_true')
    args = parser.parse_args()
    if args.installed:
        print(json.dumps(installed_identity(), sort_keys=True))
