#!/usr/bin/env python3
"""Vocabulary-parallel layers against SGLang.

  vocab_parallel_differential.py <upstream venv> <replay binary> <harness>

Runs tools/upstream_reference/vocab_parallel_differential.py on the CPU:
VocabParallelEmbedding and ParallelLMHead at every rank of TP 1, 2, 4 and 8
for padded, unpadded and LoRA-added vocabularies, the LM head also with
ModelOpt FP8 and NVFP4.
qvac_grid_vocab_parallel_replay must compute the same shard indices, padded
size and quant method, load byte-identical parameters, and return the same
local-shard embedding lookups.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, replay, harness = sys.argv[1:4]
    python = os.path.join(venv, "bin", "python")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run([python, harness, "--out", scratch], check=True, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        result = subprocess.run([replay, scratch], capture_output=True, text=True)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    if result.returncode != 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
