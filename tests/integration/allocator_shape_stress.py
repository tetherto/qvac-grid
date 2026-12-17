"""Bounded, no-flush real-text serving stress; not a performance gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request


def save(path, value):
    # Preserve malformed nonfinite API values in strict JSON evidence.
    def safe(item):
        if isinstance(item, float) and not math.isfinite(item):
            return {"nonfinite": repr(item)}
        if isinstance(item, dict):
            return {key: safe(val) for key, val in item.items()}
        if isinstance(item, list):
            return [safe(val) for val in item]
        return item
    path.write_text(json.dumps(safe(value), indent=2, allow_nan=False) + "\n")


def request(url, body, timeout):
    req = urllib.request.Request(
        url + "/generate", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def validate_response(response, prompt, output_tokens):
    ids = response["output_ids"]
    meta = response["meta_info"]
    if len(ids) != output_tokens or any(type(x) is not int or x < 0 for x in ids):
        raise ValueError("incomplete or invalid generated token IDs")
    if meta["prompt_tokens"] != len(prompt["input_ids"]):
        raise ValueError("wrong prompt token count")
    if meta["completion_tokens"] != output_tokens:
        raise ValueError("wrong completion token count")
    if meta["cached_tokens"] != 0:
        raise ValueError("prefix cache hit invalidates no-radix stress")
    if meta["finish_reason"]["type"] != "length":
        raise ValueError("unexpected finish reason")


def validate_config(config, corpus):
    command = config["launch_command"]
    no_radix = "--disable-radix-cache" in command
    no_radix |= any(command[i:i+2] == ["--cache-policy", "none"] for i in range(len(command)))
    if not no_radix:
        raise ValueError("launch_command must disable radix cache")
    if not 1 <= config["cycles"] <= 100 or not 1 <= config["output_tokens"]:
        raise ValueError("cycles/output_tokens must be positive; cycles <= 100")
    if not config["shapes"] or not config["gpu_ids"]:
        raise ValueError("shapes and physical GPU IDs are required")
    for shape in config["shapes"]:
        if shape["mode"] not in ("concurrent", "batch") or not shape["prompts"]:
            raise ValueError("shape requires concurrent/batch mode and prompt names")
        for name in shape["prompts"]:
            prompt = corpus[name]
            if not prompt["text"].strip() or not prompt["input_ids"]:
                raise ValueError("frozen prompt must retain meaningful source text and token IDs")
            if prompt["tokens"] != len(prompt["input_ids"]):
                raise ValueError("frozen prompt length mismatch")
    if len({shape["name"] for shape in config["shapes"]}) != len(config["shapes"]):
        raise ValueError("shape names must be unique")


def memory_snapshot(gpu_ids):
    command = ["nvidia-smi", "--id=" + ",".join(str(x) for x in gpu_ids),
               "--query-gpu=uuid,memory.used,memory.total",
               "--format=csv,noheader,nounits"]
    lines = subprocess.check_output(command, text=True, timeout=15).splitlines()
    rows = [line.split(",") for line in lines]
    if len(rows) != len(gpu_ids):
        raise ValueError("GPU memory sample lacks a selected device")
    return {row[0].strip(): {"used_mib": int(row[1]), "total_mib": int(row[2])}
            for row in rows}


def run(config, url, corpus, directory, *, api=request, memory=memory_snapshot):
    """Run inside an existing server lifetime. Never flush or empty its allocator."""
    validate_config(config, corpus)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "stress.json").exists():
        raise FileExistsError("refusing to replace prior stress evidence")
    save(directory / "stress-config.json", config)
    save(directory / "stress-corpus.json", corpus)
    report = dict(status="running", no_flush=True, output_tokens=config["output_tokens"],
                  waves=[], memory=[], repeatability=[], errors=[])
    def sample(phase):
        report["memory"].append(dict(phase=phase, time=time.time(),
                                     devices=memory(config["gpu_ids"])))
    def persist():
        save(directory / "stress.json", report)
    params = dict(temperature=0, max_new_tokens=config["output_tokens"], ignore_eos=True)
    timeout = config.get("request_timeout", 300)
    try:
        sample("startup")
        for cycle in range(config["cycles"]):
            for shape in config["shapes"]:
                wave = dict(cycle=cycle, shape=shape, responses=[], errors=[])
                report["waves"].append(wave)
                start = time.monotonic()
                # Requesting logprobs selects all-token logits and bypasses
                # Qwen4Exp's packed prefill path, the allocator under test.
                common = dict(sampling_params=params, stream=False)
                if shape["mode"] == "batch":
                    body = dict(common, input_ids=[corpus[n]["input_ids"] for n in shape["prompts"]])
                    raw = api(url, body, timeout)
                    wave["responses"] = raw
                    persist()  # Retain malformed/truncated replies before checking.
                    if not isinstance(raw, list) or len(raw) != len(shape["prompts"]):
                        raise ValueError("wrong explicit-batch response count")
                else:
                    barrier = threading.Barrier(len(shape["prompts"]))
                    def send(name):
                        barrier.wait(timeout=30)
                        return api(url, dict(common, input_ids=corpus[name]["input_ids"]), timeout)
                    responses = [None] * len(shape["prompts"])
                    with ThreadPoolExecutor(len(responses)) as pool:
                        futures = {pool.submit(send, n): i for i, n in enumerate(shape["prompts"])}
                        for future in as_completed(futures):
                            i = futures[future]
                            try:
                                responses[i] = future.result()
                            except Exception as error:
                                wave["errors"].append(dict(index=i, error=repr(error)))
                            wave["responses"] = responses
                            persist()
                    if wave["errors"]:
                        raise ValueError("one or more concurrent requests failed")
                for name, response in zip(shape["prompts"], wave["responses"]):
                    validate_response(response, corpus[name], config["output_tokens"])
                wave["seconds"] = time.monotonic() - start
                sample("cycle-" + str(cycle) + "/" + shape["name"])
                persist()
                print("allocator shape stress", cycle, shape["name"], "complete", flush=True)
        for shape in config["shapes"]:
            waves = [w for w in report["waves"] if w["shape"]["name"] == shape["name"]]
            report["repeatability"].append(dict(
                shape=shape["name"],
                variants_per_row=[len({tuple(w["responses"][i]["output_ids"]) for w in waves})
                                  for i in range(len(shape["prompts"]))]))
        report["status"] = "pass"
    except Exception as error:
        report["status"] = "fail"
        report["errors"].append(repr(error))
        raise
    finally:
        persist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.environ.get("QVAC_GRID_TEST_ALLOCATOR_STRESS_CONFIG"))
    args = parser.parse_args()
    if not args.config or not Path(args.config).is_file():
        print("QVAC_GRID_TEST_SKIPPED: allocator stress config is absent")
        return
    config = json.loads(Path(args.config).read_text())
    corpus_path = Path(config["corpus"])
    if not corpus_path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: frozen real-text corpus is absent")
        return
    directory = Path(config["output"])
    directory.mkdir(parents=True, exist_ok=False)
    config["corpus_sha256"] = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
    run(config, config["url"], json.loads(corpus_path.read_text())["prompts"], directory)


if __name__ == "__main__":
    main()
