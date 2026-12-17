"""Audit persistent compiler outputs against actual measurement windows.

Run outside the timed interval. Cache roots are explicit deployment inputs;
this observes their artifacts and never changes compiler dispatch or caches.
The native sidecar, Triton, Torch extensions and FlashInfer atomically publish
their compiled outputs in these roots. A write during timing invalidates the
cell, including recompilation of an existing artifact.
"""
import hashlib
from pathlib import Path


def audit(roots, windows):
    if not roots or not windows or any(end <= start for start, end in windows):
        raise ValueError('compiler cache roots and valid measurement windows required')
    artifacts = []; changed = []
    for name, directory in roots.items():
        root = Path(directory)
        if not root.is_dir():
            raise ValueError('missing compiler cache root: ' + str(root))
        count = 0
        for path in root.rglob('*'):
            if path.suffix not in ('.cubin', '.so', '.o', '.ptx') or not path.is_file():
                continue
            try:
                info = path.stat()
            except FileNotFoundError:
                continue  # An atomic compiler publication removed a temporary path.
            count += 1
            if any(start <= info.st_mtime_ns / 1e9 <= end for start, end in windows):
                changed.append(dict(cache=name, path=str(path), bytes=info.st_size,
                    modified_unix_ns=info.st_mtime_ns,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        artifacts.append(dict(cache=name, root=str(root), compiled_artifacts=count))
    if not sum(row['compiled_artifacts'] for row in artifacts):
        raise ValueError('no compiler artifacts observed in configured cache roots')
    return dict(method='persistent compiler artifact modification times',
        windows_unix=windows, caches=artifacts, writes_during_measurement=changed,
        status='fail' if changed else 'pass')
