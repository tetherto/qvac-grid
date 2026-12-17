#!/usr/bin/env python3
"""Installed source edits invalidate CuTe cache provenance without version changes."""
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

source = Path(__file__).resolve().parents[2] / 'tools/aot/triton_compile_sidecar.py'
function = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == 'cute_source_fingerprints')
scope = {'hashlib': hashlib}
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
fingerprint = scope['cute_source_fingerprints']
files = {'pkg/kernel.py': b'kernel v1', 'pkg/helper.py': b'helper', 'pkg/cache.so': b'ignored'}
distribution = SimpleNamespace(files=list(files), locate_file=lambda f:
                              SimpleNamespace(read_bytes=lambda: files[f]))
spec = {'source_files': {'example': ['pkg/*.py']}}
with patch.object(importlib.metadata, 'distribution', return_value=distribution):
    before = fingerprint(spec)
    assert set(before) == {'example:pkg/kernel.py', 'example:pkg/helper.py'}
    assert fingerprint({}) == {}
    files['pkg/kernel.py'] = b'kernel v2'
    after = fingerprint(spec)
    assert before['example:pkg/kernel.py'] != after['example:pkg/kernel.py']
    assert before['example:pkg/helper.py'] == after['example:pkg/helper.py']
    distribution.files.reverse()
    assert fingerprint(spec) == after
    for patterns in (['missing.py'], ['pkg/*.py', 'missing.py']):
        try:
            fingerprint({'source_files': {'example': patterns}})
        except RuntimeError as error:
            assert 'missing CuTe DSL source' in str(error)
        else:
            raise AssertionError('missing declared source was accepted')
print('source changes, stable ordering, binary exclusion and missing sources passed')

class SourceRoot:
    def __truediv__(self, relative):
        return SimpleNamespace(read_bytes=lambda: files[relative])

files['unquant.py'] = b'pinned selector v1'
spec = {'sglang_source_files': ['unquant.py']}
before = fingerprint(spec, SourceRoot())
assert before == {'sglang:unquant.py': hashlib.sha256(files['unquant.py']).hexdigest()}
files['unquant.py'] = b'pinned selector v2'
assert before != fingerprint(spec, SourceRoot())
try:
    fingerprint(spec)
except RuntimeError as error:
    assert 'SGLang source root' in str(error)
else:
    raise AssertionError('missing declared SGLang source root was accepted')
print('SGLang selector edits invalidate CuTe modules and missing roots reject')

function = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == 'cute_upstream_source_fingerprints')
scope['Path'] = Path
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
fingerprint_upstream = scope['cute_upstream_source_fingerprints']
root = Path(__file__).resolve().parents[2]
spec = {'upstream_source_globs': ['tools/aot/cute_dsl_kernels.py', 'tools/refactor_gate/*.json']}
result = fingerprint_upstream(spec, root)
assert result['tools/aot/cute_dsl_kernels.py'] == hashlib.sha256((root / 'tools/aot/cute_dsl_kernels.py').read_bytes()).hexdigest()
assert fingerprint_upstream({}, root) == {}
try:
    fingerprint_upstream({'upstream_source_globs': ['missing/**/*.py']}, root)
except RuntimeError as error:
    assert 'missing upstream CuTe DSL source' in str(error)
else:
    raise AssertionError('missing upstream CuTe tree was accepted')
print('vendored CuTe source fingerprints passed')

# Optional source-aware CPU preflight: validate the actual declared globs,
# including package directories, before a GPU sidecar tries to compile them.
if upstream := os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE'):
    entries = json.loads((root / 'kernels/specs/cute_dsl_kernels.json').read_text())['kernels']
    for entry in entries:
        if entry.get('upstream_source_globs'):
            files = fingerprint_upstream(entry, Path(upstream))
            assert files, entry['id']
            print(entry['id'], 'declared upstream sources:', len(files))
