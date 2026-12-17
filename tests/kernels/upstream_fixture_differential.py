#!/usr/bin/env python3
"""A native kernel test against a fixture SGLang writes.

  upstream_fixture_differential.py <sglang venv> <generator> <device> <smoke> [smoke args...]

Runs `<generator> <fixture> --device <device>` with the given virtualenv's
Python, then `<smoke> [smoke args...] <fixture>`, whose exit code is the
test's.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, generator, device, smoke, *smoke_args = sys.argv[1:]
    with tempfile.TemporaryDirectory() as scratch:
        fixture = os.path.join(scratch, "fixture.safetensors")
        subprocess.run([os.path.join(venv, "bin", "python"), "-W", "ignore", generator,
                        fixture, "--device", device], check=True)
        return subprocess.run([smoke, *smoke_args, fixture]).returncode


if __name__ == "__main__":
    sys.exit(main())
