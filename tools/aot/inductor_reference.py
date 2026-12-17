"""Load the oracle's actual function body for offline Inductor regeneration."""
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess


def source_function(source, name, namespace):
    tree = ast.parse(source.read_text(), filename=str(source))
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise ValueError(f'expected one upstream function {name}, found {len(matches)}')
    node = matches[0]
    node.decorator_list = []  # The recording driver applies SGLang's compile mode.
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    scope = dict(namespace)
    exec(compile(module, str(source), 'exec'), scope)
    return scope[name]


def provenance(cache, source, name, shapes):
    import torch
    versions = {}
    for package in ('torch', 'triton', 'flashinfer-python', 'nvidia-cutlass-dsl',
                    'nvidia-cudnn-cu13', 'nvidia-cublas', 'sgl-deep-gemm'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    data = dict(source_file=str(source.resolve()), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                function=name, shapes=shapes, versions=versions, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                    '--format=csv,noheader'], text=True).splitlines())
    (Path(cache)/'reference.json').write_text(json.dumps(data, indent=2)+'\n')
