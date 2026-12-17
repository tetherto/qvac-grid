"""SGLang's real argument parser versus native CLI and rank transport (CPU only)."""
import argparse
import contextlib
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
HASHES = {
    "server_args.py": "2dd2945d5ffd012d8093ab966638e5c11f89786e6335058fa90d41e5219980a6",
    "arg_groups/arg_utils.py": "ee860fa73a4f8d72f08ffd87330d10c04678d4131d0345a60e4210f32c8621e6",
    "arg_groups/fields/spec.py": "733a6025dffa09ff73ec700957c3336e9fa876c282f9d8c13e3082929c63af0a",
}
FIELDS = """speculative_algorithm speculative_draft_model_path
speculative_dflash_block_size speculative_draft_window_size speculative_draft_sink_size
speculative_use_block_verification speculative_use_rejection_sampling
speculative_draft_attention_backend speculative_draft_kv_cache_dtype
speculative_dflash_draft_kv_ring""".split()


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if (not source or not Path(source, "python/sglang/srt/arg_groups/fields/spec.py").is_file()
            or not python or not Path(python).is_file()):
        print("QVAC_GRID_TEST_SKIPPED: upstream source and venv required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    source = Path(source)
    # Runtime source exports need not carry Git metadata. Bind the schema and
    # actual parser implementation to their recorded hashes, as the component
    # tests do.
    for relative, expected_sha in HASHES.items():
        path = source / "python/sglang/srt" / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha, (PIN, path)
    sys.path.insert(0, str(source / "python"))
    from sglang.srt.server_args import ServerArgs
    parser = argparse.ArgumentParser(allow_abbrev=False)
    ServerArgs.add_cli_args(parser)
    cases = [[], ["--speculative-algorithm", "DFLASH"],
             ["--speculative-algorithm", "dflash"], ["--speculative-algorithm=dFlAsH"]]
    for name in ("speculative_dflash_block_size", "speculative_draft_window_size",
                 "speculative_draft_sink_size"):
        flag = "--" + name.replace("_", "-")
        for value, equals in itertools.product(
                [-1, 0, 1, 8, 16, 2**32, 2**63 - 1, -(2**63)], [False, True]):
            cases.append([f"{flag}={value}"] if equals else [flag, str(value)])
        cases.extend([[flag], [flag, "1.5"], [flag, "bad"]])
        cases.append([flag, "8", flag, "16"])
    flags = ["--speculative-use-block-verification", "--speculative-use-rejection-sampling"]
    for block, rejection in itertools.product([False, True], repeat=2):
        cases.append([f for f, enabled in zip(flags, [block, rejection]) if enabled])
    for flag in flags:
        cases.extend([[flag, flag], [flag + "=false"], [flag, "true"]])
    for backend in ["fa3", "fa4", "flashinfer", "triton", "cutedsl_mla", "trtllm_mla",
                    "ascend", "intel_xpu", "trtllm_mha", "plugin_backend", ""]:
        cases.append(["--speculative-draft-attention-backend", backend])
    for dtype in ["auto", "fp8_e5m2", "fp8_e4m3", "bf16", "bfloat16", "fp8", "nvfp4", ""]:
        cases.append(["--speculative-draft-kv-cache-dtype", dtype])
    cases.extend([["--speculative-draft-kv-cache-dtype"],
                  ["--speculative-draft-kv-cache-dtype", "bf16", "--speculative-draft-kv-cache-dtype=auto"]])
    cases.extend([["--speculative-draft-model", "draft"],
                  ["--speculative-draft-model-path", "first", "--speculative-draft-model=last"],
                  ["--speculative-draft-model=first", "--speculative-draft-model-path", "last"],
                  ["--speculative-draft-model"], ["--speculative-draft-attention-backend"],
                  ["--speculative-dflash-draft-kv-ring"],
                  ["--speculative-dflash-draft-kv-ring=true"],
                  ["--speculative-algorithm", "DFLASH", "--speculative-draft-model", "draft",
                   "--speculative-dflash-block-size", "16", "--speculative-draft-window-size", "64",
                   "--speculative-draft-sink-size", "0", *flags,
                   "--speculative-draft-attention-backend", "fa3"]])
    rejected = 0
    for case in cases:
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                expected = vars(parser.parse_args(["--model-path", "fixture", *case]))
            except SystemExit:
                expected = None
        native = subprocess.run([sys.argv[1], "--model-path", "fixture", "--artifacts", "fixture", *case],
                                text=True, capture_output=True)
        if expected is None:
            assert native.returncode == 2, (case, native.stdout, native.stderr)
            rejected += 1
            continue
        assert native.returncode == 0, (case, native.stderr)
        actual = json.loads(native.stdout)
        for field in FIELDS:
            reference = expected.get(field, False if field.endswith("draft_kv_ring") else None)
            if field in {"speculative_algorithm", "speculative_draft_model_path",
                         "speculative_draft_attention_backend"} and reference is None:
                reference = ""
            assert actual[field] == reference, (case, field, actual[field], reference)
        explicit = actual["explicit_server_options"]
        assert "--speculative-draft-model" not in explicit, explicit
        if any(word.split("=", 1)[0] == "--speculative-draft-model" for word in case):
            assert "--speculative-draft-model-path" in explicit, explicit
    print(f"{len(cases)} T CLI/transport cases pass ({rejected} matching rejections)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
