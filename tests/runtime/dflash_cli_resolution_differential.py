"""Real SGLang CLI -> common checks -> DFlash hook versus native rank transport."""
import argparse
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

from dflash_cli_differential import HASHES as PARSER_HASHES
from dflash_server_args_differential import cases, common_oracle, oracle, oracle_modules


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if (not source or not Path(source, "python/sglang/srt/server_args.py").is_file()
            or not python or not Path(python).is_file()):
        print("QVAC_GRID_TEST_SKIPPED: upstream source and venv required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    source = Path(source)
    for name, expected in PARSER_HASHES.items():
        assert hashlib.sha256((source / "python/sglang/srt" / name).read_bytes()).hexdigest() == expected
    sys.path.insert(0, str(source / "python"))
    from sglang.srt.server_args import ServerArgs
    parser = argparse.ArgumentParser(allow_abbrev=False)
    ServerArgs.add_cli_args(parser)
    env, ring = oracle_modules(source)
    common = common_oracle(source)
    base = cases()[0]
    rows = []

    def add(flags, **changes):
        cli = ["--speculative-algorithm", "DFLASH", *flags]
        parsed = vars(parser.parse_args(["--model-path", "target", *cli]))
        row = copy.deepcopy(base)
        # Platform and checkpoint are borrowed services; CLI fields come only
        # from the real parser. No checkpoint, runtime defaults or GPU needed.
        for key in row["args"]:
            if key in parsed:
                row["args"][key] = parsed[key]
        row["args"]["device"] = "cuda"
        row["cli"] = cli
        row.update(changes)
        validation = dict(common=True, coordination=row["coordination"], args={
            key: parsed[key] for key in (
                "speculative_algorithm", "speculative_use_block_verification",
                "speculative_use_rejection_sampling", "speculative_draft_window_size",
                "speculative_draft_sink_size", "enable_multi_layer_eagle")})
        validation["args"].update(device="cuda", disaggregation_mode="null",
                                  disaggregation_decode_enable_radix_cache=False)
        first = common(validation)
        if "error" in first:
            expected = dict(error=first["error"], loads=0, ring_calls=0,
                            warnings=len(first["warnings"]))
        else:
            expected = oracle(row, env, ring)
            expected["warnings"] += len(first["warnings"])
        rows.append((row, expected))

    for path, backend, inherited, block in itertools.product(
            [None, "", "draft"], [None, "", "fa3", "trtllm_mla", "invalid"],
            [None, "fa3"], [None, 0, 8]):
        flags = []
        for flag, value in (("--speculative-draft-model", path),
                            ("--speculative-draft-attention-backend", backend),
                            ("--prefill-attention-backend", inherited),
                            ("--speculative-dflash-block-size", block)):
            if value is not None:
                flags.extend([flag, str(value)])
        add(flags)
    for window, sink, block, tokens, verify, pp in itertools.product(
            [None, -1, 0, 4, 16], [None, -1, 0, 8], [None, 8],
            [None, 0, 16], [False, True], [1, 2]):
        flags = ["--speculative-draft-model-path", "draft", "--pp-size", str(pp)]
        for flag, value in (("--speculative-draft-window-size", window),
                            ("--speculative-draft-sink-size", sink),
                            ("--speculative-dflash-block-size", block),
                            ("--speculative-num-draft-tokens", tokens)):
            if value is not None:
                flags.extend([flag, str(value)])
        if verify:
            flags.append("--speculative-use-block-verification")
        add(flags)
    for first, last in itertools.product(["", "draft"], repeat=2):
        for backend in ["", "fa3"]:
            add(["--speculative-draft-model-path", first, "--speculative-draft-model=" + last,
                 "--speculative-draft-attention-backend", "fa3",
                 "--speculative-draft-attention-backend=" + backend,
                 "--speculative-num-steps", "0", "--speculative-eagle-topk", "0",
                 "--max-running-requests", "8"])
    proc = subprocess.run([sys.argv[1]], input="".join(json.dumps(row) + "\n" for row, _ in rows),
                          text=True, capture_output=True, check=True, timeout=90)
    actual = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual) == len(rows), proc
    for value, (row, expected) in zip(actual, rows):
        assert value == expected, (row, value, expected)
    print(f"{len(rows)} exact T CLI/common/DFlash resolution cases; "
          f"{sum('error' in expected for _, expected in rows)} matching rejections")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
