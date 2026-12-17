#!/usr/bin/env python3
"""Native FlashInfer GDN prefill against the FlashInfer release.

  flashinfer_gdn_prefill_differential.py <flashinfer venv> <smoke binary> <generator> <manifest> <device> [generator args]

Writes the reference fixture with tools/upstream_reference/gdn_prefill_fixture.py
(FlashInfer from the given virtualenv; extra arguments such as --heads go to
the generator) and runs qvac_grid_flashinfer_gdn_prefill_smoke on it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, smoke, generator, manifest, device = sys.argv[1:6]
    extra = sys.argv[6:]
    with tempfile.TemporaryDirectory() as scratch:
        fixture = os.path.join(scratch, "gdn_prefill.safetensors")
        subprocess.run([os.path.join(venv, "bin", "python"), "-W", "ignore", generator,
                        fixture, "--device", device, *extra], check=True)
        return subprocess.run([smoke, manifest, device, fixture]).returncode


if __name__ == "__main__":
    sys.exit(main())
