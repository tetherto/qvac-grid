#!/usr/bin/env python3
"""Attach verified oracle recordings to an independent preparation package."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_layout import SHARED_DIRECTORY, kernel_path, take_shared_kernels


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def verify(package, manifest):
    # A kernel the package shares with its target's other packages is stored
    # once in <target>/_shared (package_layout.py).
    shared = (package / '..' / SHARED_DIRECTORY).resolve()
    for row in manifest['kernels'] + manifest['data_files']:
        path = kernel_path(package, row)
        if not (path.resolve().is_relative_to(package.resolve())
                or row.get('shared') and path.resolve().is_relative_to(shared)):
            raise ValueError(f'file outside package: {path}')
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError(f'package hash/size mismatch: {path}')


def stage(package, output, revision, recordings):
    package, output = Path(package), Path(output)
    if output.exists():
        raise ValueError(f'output already exists: {output}')
    if output.resolve().is_relative_to(package.resolve()):
        raise ValueError('output must be outside the input package')
    manifest = json.loads((package / 'manifest.json').read_text())
    if not manifest.get('preparation_only') or manifest['upstream_sglang_commit'] != revision:
        raise ValueError('requires a preparation package for the selected revision')
    verify(package, manifest)
    cells = []
    for directory in map(Path, recordings):
        receipt_path = directory / 'receipt.json'
        receipt = json.loads(receipt_path.read_text())
        if receipt['status'] != 'pass' or receipt['source']['revision'] != revision:
            raise ValueError(f'recording revision/status mismatch: {directory}')
        name = 'triton_tuning.json'
        path = directory / name
        expected = [row['sha256'] for row in receipt['files'] if Path(row['path']).name == name]
        if expected != [digest(path)]:
            raise ValueError(f'recording hash mismatch: {path}')
        cells.append(dict(cell=directory.name, source=receipt['source'],
                          identity_sha256=receipt['identity_sha256'],
                          receipt_sha256=digest(receipt_path),
                          inputs=[dict(file=name, sha256=digest(path))],
                          tuning=json.loads(path.read_text())))
    if not cells:
        raise ValueError('at least one recording is required')
    name = 'target-reference-recordings.json'
    if any(row['file'] == name for row in manifest['data_files']):
        raise ValueError('package already has reference recordings')
    # Build outputs are mutable. Hardlinks silently invalidate staged manifests
    # when the next incremental build refreshes an ABI/data file in place.
    shutil.copytree(package, output, copy_function=shutil.copy2)
    # The output is independent of the target directory: it holds its own
    # copy of every shared kernel.
    for file, path in take_shared_kernels(package, manifest['kernels']).items():
        shutil.copy2(path, output / file)
    path = output / name
    path.write_text(json.dumps(dict(upstream_revision=revision, preparation_only=True,
                                    cells=cells), indent=2) + '\n')
    manifest['data_files'].append(dict(name='target_reference_recordings', file=name,
                                      sha256=digest(path), bytes=path.stat().st_size))
    manifest.setdefault('reference_data_revisions', {})[name] = revision
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    verify(output, manifest)
    return dict(package=output.name, manifest_sha256=digest(output / 'manifest.json'),
                records=len(manifest['kernels'] + manifest['data_files']), cells=len(cells),
                reference_revision=manifest['reference_revision'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--recording', type=Path, action='append', required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.package, args.output, args.revision, args.recording)))
