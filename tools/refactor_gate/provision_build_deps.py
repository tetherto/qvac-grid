#!/usr/bin/env python3
"""Extract hash-pinned Ubuntu 22.04 amd64 build inputs without root/toolchain writes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request


def provision(destination, cache, lock):
    rows = json.loads(lock.read_text())
    cache.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    for row in rows:
        archive = cache/row['url'].rsplit('/', 1)[-1]
        if not archive.exists():
            with urllib.request.urlopen(row['url'], timeout=120) as response:
                archive.write_bytes(response.read())
        if hashlib.sha256(archive.read_bytes()).hexdigest() != row['sha256']:
            raise RuntimeError(f'SHA-256 mismatch: {archive}')
    # Verify every archive before publishing any input.
    for row in rows:
        subprocess.run(['dpkg-deb', '-x', str(cache/row['url'].rsplit('/', 1)[-1]),
                        str(destination)], check=True)
    (destination/'usr/qvac-grid-build-deps.json').write_text(lock.read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    provision(args.destination, args.cache, Path(__file__).with_name('build-deps.lock.json'))
