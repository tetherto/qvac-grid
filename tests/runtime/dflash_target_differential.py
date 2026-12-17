"""Replay complete target fixtures recorded from SGLang; never accept partial oracle output."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    automatic_capacity = "--automatic-capacity" in sys.argv[2:]
    filtered_generation = "--filtered-generation" in sys.argv[2:]
    sampled_generation = "--sampled-generation" in sys.argv[2:]
    multi_round = "--multi-round" in sys.argv[2:]
    with_prefill = multi_round or "--prefill-generation" in sys.argv[2:]
    with_generation = sampled_generation or with_prefill or "--generation" in sys.argv[2:]
    with_completion = with_generation or "--completion" in sys.argv[2:]
    with_draft = "--draft" in sys.argv[2:] or with_completion
    names = ("QVAC_GRID_TEST_UPSTREAM_SOURCE", "QVAC_GRID_TEST_DFLASH_MANIFEST",
             "QVAC_GRID_TEST_DFLASH_AUTO_FILTERED_FIXTURE" if automatic_capacity and filtered_generation else
             "QVAC_GRID_TEST_DFLASH_AUTO_FIXTURE" if automatic_capacity else
             "QVAC_GRID_TEST_DFLASH_FILTERED_FIXTURE" if filtered_generation else
             "QVAC_GRID_TEST_DFLASH_TARGET_FIXTURE")
    if not all(os.environ.get(name) and Path(os.environ[name]).exists() for name in names):
        print("QVAC_GRID_TEST_SKIPPED: T source, package and full target fixtures required")
        return 77
    source, manifest, fixtures = (Path(os.environ[name]) for name in names)
    if sampled_generation:
        multi_round = json.loads((fixtures / "rounds.json").read_text())["rounds"] > 1
    if multi_round:
        path = fixtures / "rounds.json"
        if not path.is_file() or json.loads(path.read_text())["rounds"] < 2:
            print("QVAC_GRID_TEST_SKIPPED: consecutive round fixtures required")
            return 77
        for index in range(1, json.loads(path.read_text())["rounds"]):
            for bs in (1, 8):
                for name in (f"c{bs}/complete", f"c{bs}/completion-complete", f"draft-c{bs}/complete"):
                    if not (fixtures / f"round-{index}" / name).is_file():
                        raise RuntimeError(f"incomplete consecutive oracle: round {index} {name}")
                if sampled_generation and not (fixtures / f"round-{index}/sampling-c{bs}.json").is_file():
                    raise RuntimeError(f"missing sampled parameters: round {index} C{bs}")
    for bs in (1, 8):
        if sampled_generation and not (fixtures / f"sampling-c{bs}.json").is_file():
            print("QVAC_GRID_TEST_SKIPPED: matching sampled generation fixture required")
            return 77
        if filtered_generation:
            info = json.loads((fixtures / f"sampling-c{bs}.json").read_text())
            if not (info.get("need_top_k") or info.get("need_top_p")):
                raise RuntimeError("filtered generation requires matching filtered parameters")
        if not sampled_generation and (fixtures / f"sampling-c{bs}.json").is_file():
            raise RuntimeError("greedy replay cannot consume sampled generation fixtures")
        if with_prefill and not (fixtures / f"prefill-c{bs}/complete").is_file():
            print("QVAC_GRID_TEST_SKIPPED: matching prompt forward fixture required")
            return 77
        if not (fixtures / f"c{bs}/complete").is_file():
            raise RuntimeError(f"incomplete C{bs} oracle; regenerate fixtures")
        if with_draft and not (fixtures / f"draft-c{bs}/complete").is_file():
            print("QVAC_GRID_TEST_SKIPPED: matching full draft fixture required")
            return 77
        if with_completion and not (fixtures / f"c{bs}/completion-complete").is_file():
            print("QVAC_GRID_TEST_SKIPPED: matching full round completion fixture required")
            return 77
    for path, expected in json.loads((fixtures / "source-hashes.json").read_text()).items():
        assert hashlib.sha256((source / "python/sglang/srt" / path).read_bytes()).hexdigest() == expected, path
    args = json.loads((fixtures / "server-args.json").read_text())
    if automatic_capacity and args.get("max_total_tokens") is not None:
        raise RuntimeError("automatic-capacity qualification requires an uncapped T fixture")
    model = Path(args["model_path"])
    if not (model / "config.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: fixture target checkpoint required")
        return 77
    if with_draft and not (Path(args["speculative_draft_model_path"]) / "config.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: fixture draft checkpoint required")
        return 77
    command = [sys.argv[1], str(manifest), str(model), str(fixtures)]
    if sampled_generation:
        command.append("--sampled-generation")
    elif multi_round:
        command.append("--multi-round")
    elif with_prefill:
        command.append("--prefill-generation")
    elif with_generation:
        command.append("--generation")
    elif with_completion:
        command.append("--completion")
    elif with_draft:
        command.append("--draft")
    if "--compact-startup" in sys.argv[2:]:
        command.append("--compact-startup")
    if "--draft-graphs" in sys.argv[2:]:
        command.append("--draft-graphs")
    if "--target-graphs" in sys.argv[2:]:
        command.append("--target-graphs")
    return subprocess.run(command).returncode


if __name__ == "__main__":
    raise SystemExit(main())
