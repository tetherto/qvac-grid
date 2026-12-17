#!/usr/bin/env python3
"""The native symmetric-memory collectives against SGLang's.

  symm_mem_differential.py <upstream venv> <generator> <world> <smoke> [smoke args...]

Runs `<generator> <fixture> --world <world>` with the given virtualenv's
Python (one process per rank, the reference's own communicators), then
`<smoke> [smoke args...] <fixture>`, whose exit code is the test's.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, generator, world, smoke, *smoke_args = sys.argv[1:]
    with tempfile.TemporaryDirectory() as scratch:
        fixture = os.path.join(scratch, "fixture.safetensors")
        subprocess.run([os.path.join(venv, "bin", "python"), "-W", "ignore", generator,
                        fixture, "--world", world], check=True)
        return subprocess.run([smoke, *smoke_args, fixture]).returncode


if __name__ == "__main__":
    sys.exit(main())
