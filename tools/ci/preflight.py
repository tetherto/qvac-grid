#!/usr/bin/env python3
"""Read-only GPU/model/package diagnostics; missing inputs are failures, not skips."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'aot'))
from package_layout import SHARED_DIRECTORY, kernel_path  # noqa: E402


def check_package_pin(manifest, receipt):
    revision = receipt.get('dependencies', {}).get('sglang')
    if not revision or revision != manifest.get('upstream_sglang_commit'):
        raise ValueError(f'package manifest upstream pin {manifest.get("upstream_sglang_commit")} '
                         f'differs from compiled kernel pin {revision}')


def configured_templates(cache):
    for line in cache.splitlines():
        if line.startswith('QVAC_GRID_PACKAGE_TEMPLATE_DIR:PATH='):
            return Path(line.split('=', 1)[1]).resolve(strict=True)
    raise ValueError('build has no configured package template directory')


def inspect(model=None, package=None, server=None, build=None):
    errors = []
    report = {'status': 'failed', 'errors': errors}
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version,compute_cap',
                                 '--format=csv,noheader'], capture_output=True, text=True, check=True)
        report['gpu'] = result.stdout.strip().splitlines()
        report['driver_warnings'] = result.stderr.strip()
        lib = ctypes.CDLL('libcuda.so.1')
        code = lib.cuInit(0)
        report['cuInit'] = code
        if code == 0:
            device = ctypes.c_int()
            major, minor = ctypes.c_int(), ctypes.c_int()
            if lib.cuDeviceGet(ctypes.byref(device), 0) or lib.cuDeviceComputeCapability(
                    ctypes.byref(major), ctypes.byref(minor), device):
                errors.append('cannot query first visible CUDA device')
            else:
                report['cuda_target'] = f'sm{major.value}{minor.value}'
        if code:
            errors.append(f'CUDA initialization failed with code {code}')
    except (OSError, subprocess.CalledProcessError) as exc:
        errors.append(f'GPU discovery failed: {exc}')
    if model:
        try:
            model = Path(model).resolve(strict=True)
            config = json.loads((model/'config.json').read_text())
            index = json.loads((model/'model.safetensors.index.json').read_text())
            shards = sorted(set(index['weight_map'].values()))
            # Checkpoint index filenames must stay inside its snapshot directory.
            if any(Path(f).is_absolute() or '..' in Path(f).parts for f in shards):
                raise ValueError('checkpoint index path escapes snapshot')
            missing = [f for f in shards if not (model/f).is_file()]
            report['checkpoint'] = dict(path=str(model), architectures=config.get('architectures'),
                quantization=config.get('quantization_config', {}).get('quant_algo'),
                shards=len(shards), missing=missing,
                config_sha256=hashlib.sha256((model/'config.json').read_bytes()).hexdigest())
            if missing or not (model/'tokenizer.json').is_file():
                errors.append('checkpoint is missing weight shards or tokenizer.json')
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f'checkpoint inspection failed: {exc}')
    else:
        errors.append('a checkpoint path is required for serving validation')
    build_source = None
    template_root = None
    if build:
        try:
            build = Path(build).resolve(strict=True)
            cache = (build/'CMakeCache.txt').read_text()
            if f'CMAKE_HOME_DIRECTORY:INTERNAL={ROOT}\n' not in cache:
                raise ValueError('build does not belong to this checkout')
            build_source = build
            template_root = configured_templates(cache)
            report['build_dir'] = str(build)
            report['package_templates'] = str(template_root)
        except (OSError, ValueError) as exc:
            errors.append(f'build provenance inspection failed: {exc}')
    else:
        errors.append('a configured source build is required for current package provenance')
    if package:
        try:
            package = Path(package).resolve(strict=True)
            manifest = json.loads((package/'manifest.json').read_text())
            target = manifest['target']
            if report.get('cuda_target') and report['cuda_target'] != target:
                errors.append('package target does not match the first visible CUDA device')
            if template_root is None:
                raise ValueError('configured build templates are required')
            template = json.loads((template_root/package.name/'manifest.json').read_text())
            expected = {k['file']: k for k in template['kernels']}
            report['provenance_basis'] = 'configured build receipts, not last validated binary hashes'
            stale, missing, corrupt = [], [], []
            for kernel in manifest['kernels']:
                name = kernel['file']
                path = kernel_path(package, kernel).resolve()
                # A shared kernel is in the target's store (tools/aot/package_layout.py).
                home = package.parent/SHARED_DIRECTORY if kernel.get('shared') else package
                if not path.is_relative_to(home):
                    raise ValueError(f'kernel path escapes package: {name}')
                if not path.is_file():
                    missing.append(name)
                elif hashlib.sha256(path.read_bytes()).hexdigest() != kernel['sha256']:
                    corrupt.append(name)
                receipt_path = build_source/'aot'/target/(name+'.provenance.json') if build_source else None
                if name not in expected or not receipt_path or not receipt_path.is_file():
                    stale.append(name)
                else:
                    receipt = json.loads(receipt_path.read_text())
                    check_package_pin(manifest, receipt)
                    built_binary = build_source/'aot'/target/name
                    if (receipt.get('sources_sha256') != kernel.get('source_sha256') or
                        not built_binary.is_file() or
                        hashlib.sha256(built_binary.read_bytes()).hexdigest() != kernel['sha256']):
                        stale.append(name)
            absent = sorted(set(expected)-{k['file'] for k in manifest['kernels']})
            report['package'] = dict(path=str(package), target=target, kernels=len(manifest['kernels']),
                missing=missing, corrupt=corrupt, stale=stale, absent=absent)
            if missing or corrupt or stale or absent:
                errors.append('kernel package is incomplete, corrupt or differs from current source provenance')
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f'package inspection failed: {exc}')
    else:
        errors.append('a compiled kernel package is required for serving validation')
    if server:
        server = Path(server).resolve()
        report['server'] = str(server)
        if not server.is_file():
            errors.append('server executable does not exist')
        else:
            result = subprocess.run(['ldd', str(server)], capture_output=True, text=True)
            report['server_libraries'] = result.stdout
            if result.returncode or 'not found' in result.stdout:
                errors.append('server has unresolved runtime libraries')
    else:
        errors.append('a server executable is required for serving validation')
    report['status'] = 'passed' if not errors else 'failed'
    report['scope'] = 'input preflight only; does not qualify GPU kernels, serving or source build identity'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--package', type=Path)
    parser.add_argument('--server', type=Path)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.model, args.package, args.server, args.build_dir)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')
    print(json.dumps({key: report[key] for key in ('status', 'errors', 'scope')}, indent=2))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
