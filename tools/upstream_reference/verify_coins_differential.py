#!/usr/bin/env python3
"""Bitwise EAGLE verify coins against SGLang, including unseeded RNG."""
import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: no CUDA device")
        return 0
    from sglang.srt.speculative.eagle_utils import _verify_coins

    cases = []
    for width in (2, 4, 8, 1024):
        for name, seeds, lengths in (
            ("batch", [12345, 67890, 12345, -1, -(1 << 63)], [7, 9, 7, 4096, 8192]),
            ("alone", [12345], [7]),
            ("permuted", [67890, 12345], [9, 7]),
            ("advanced", [12345], [8]),
        ):
            cases.append(dict(name=f"{name}-{width}", seeds=seeds, lengths=lengths,
                              width=width, seeded=True))
        cases.append(dict(name=f"unseeded-{width}", seeds=[], lengths=[7, 9, 11],
                          width=width, seeded=False))
    args.out.mkdir(parents=True, exist_ok=True)
    expected = {}
    for case in cases:
        torch.manual_seed(1234)
        seeds = torch.tensor(case["seeds"], dtype=torch.int64, device="cuda").to(torch.uint64)
        expected[case["name"]] = _verify_coins(
            sampling_info=SimpleNamespace(sampling_seed=seeds if case["seeded"] else None),
            seq_lens=torch.tensor(case["lengths"], device="cuda", dtype=torch.int64),
            draft_token_num=case["width"],
            candidates=torch.zeros((len(case["lengths"]), case["width"]),
                                   device="cuda", dtype=torch.int64), device="cuda")
    fixture = args.out / "cases.json"
    fixture.write_text(json.dumps(cases))
    native = args.out / "native"
    subprocess.run([str(args.replay), str(args.manifest), str(fixture), str(native)], check=True)
    for name, values in expected.items():
        for suffix, tensor in zip(("coins", "final"), values):
            want = tensor.cpu().contiguous().numpy().tobytes()
            (args.out / f"{name}.{suffix}.upstream").write_bytes(want)
            if (native / f"{name}.{suffix}").read_bytes() != want:
                raise AssertionError(f"verify coins differ from upstream: {name}.{suffix}")
    print(f"PASS: {len(cases) * 2} bitwise verify-coin comparisons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
