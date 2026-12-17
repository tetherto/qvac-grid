#!/usr/bin/env python3
"""Seeded binary buffers, padding/block/file-read boundaries vs hashlib."""
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

probe = sys.argv[1]
rng = random.Random(0x1804)
lengths = list(range(0, 130)) + [255, 256, 257, 511, 512, 513, 4095, 4096,
    4097, 1048575, 1048576, 1048577, 3*1048576+57]
lengths += [rng.randrange(130, 20000) for _ in range(32)]
# Keep all scratch under the caller's configured workspace, never OS temp.
root = os.environ.get('TMPDIR')
if not root:
    print('SKIP: TMPDIR workspace is required')
    sys.exit(77)
with tempfile.TemporaryDirectory(dir=root, prefix='sha256-') as directory:
    file = Path(directory) / 'bytes'
    for backend in ('auto', 'portable', 'sha-ni', 'armv8'):
        result = subprocess.run([probe, backend], capture_output=True, text=True)
        if result.returncode == 77:
            print(result.stdout.strip())
            continue
        result.check_returncode()
        for n in lengths:
            data = rng.randbytes(n)
            file.write_bytes(data)
            expected = hashlib.sha256(data).hexdigest()
            chunks = (1, 55, 64, 65, 4093) if n < 130 else (63, 65537)
            for chunk in chunks:
                result = subprocess.run([probe, backend, str(chunk), str(file)],
                    check=True, capture_output=True, text=True)
                assert result.stdout.splitlines() == [expected, expected], (backend,n,chunk)
        print(f'PASS {backend}: {len(lengths)} binary buffers vs hashlib')
