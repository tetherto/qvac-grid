#!/usr/bin/env python3
"""Production automatic versus explicit GDN prefill selection."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("server", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--prefix-cache", action="store_true")
    parser.add_argument("--qwen4", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--expected-backend", choices=("triton", "flashinfer"), default="flashinfer")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    scratch = os.environ.get("TMPDIR")
    if not scratch or not Path(scratch).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set TMPDIR to a test scratch directory")
        return
    config = json.loads((args.model / "config.json").read_text())
    config = config.get("text_config", config)
    if (config.get("linear_key_head_dim", 128), config.get("linear_value_head_dim", 128)) != (128, 128):
        print("QVAC_GRID_TEST_SKIPPED: FlashInfer automatic domain requires head width 128")
        return
    import torch
    if torch.cuda.get_device_capability()[0] != 9:
        print("QVAC_GRID_TEST_SKIPPED: native FlashInfer prefill recipe requires SM90")
        return
    # Use a real-text corpus, frozen once for both server launches.
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tokens = tokenizer.encode("The scheduler groups requests and the model updates their attention state. " * 120).ids
    # Unaligned tracked lengths need FlashInfer checkpoints, including after
    # chunked prefill and a cached prefix. The previous Triton layout threw.
    lengths = (255, 257, 1000, 1300) if args.prefix_cache else (16, 65, 129, 300)
    prompts = [tokens[:n] for n in lengths]
    output = Path(tempfile.mkdtemp(prefix="gdn-backend-startup-", dir=scratch))
    (output / "prompts.json").write_text(json.dumps(prompts))
    results = []
    for mode in ("automatic", "explicit"):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        command = [str(args.server), "--model", str(args.model), "--artifacts", str(args.artifacts),
                   "--tp-size", "2" if args.qwen4 else "1", "--context-length", "8192" if args.qwen4 else "2048",
                   "--max-total-tokens", "8256" if args.qwen4 else "4096",
                   "--max-running-requests", "8", "--max-mamba-cache-size", "32",
                   "--mem-fraction-static", "0.9", "--chunked-prefill-size", str(args.chunk_size),
                   "--disable-cuda-graph", "--prefill-decode-interval", "0",
                   "--random-seed", "7", "--host", "127.0.0.1", "--port", str(port)]
        if args.qwen4:
            command += ["--ep-size", "2"]
        elif not args.prefix_cache:
            command += ["--attention-backend", "flashinfer"]
        if not args.prefix_cache:
            command += ["--cache-policy", "none"]
        if args.deterministic:
            command += ["--enable-deterministic-inference"]
        if args.graphs:
            command.remove("--disable-cuda-graph")
        if mode == "explicit":
            command += ["--linear-attn-prefill-backend", args.expected_backend]
        (output / f"{mode}-command.json").write_text(json.dumps(command))
        log_path = output / f"{mode}.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, QVAC_GRID_RANK_WORKER=str(args.worker)), start_new_session=True)
            try:
                deadline = time.monotonic() + 1200
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"{mode} startup failed; see {log_path}")
                    try:
                        with urllib.request.urlopen(url + "/health", timeout=2):
                            break
                    except (OSError, urllib.error.URLError):
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"{mode} startup; see {log_path}")
                        time.sleep(1)
                assert f"GDN backends: decode=triton prefill={args.expected_backend} verify=triton" in log_path.read_text()
                responses = []
                for ids in [*prompts, prompts]:
                    body = {"input_ids": ids, "sampling_params": {"temperature": 0,
                            "max_new_tokens": 24, "ignore_eos": True},
                            "return_logprob": True, "top_logprobs_num": 3}
                    request = urllib.request.Request(url + "/generate", json.dumps(body).encode(),
                                                     {"Content-Type": "application/json"})
                    with urllib.request.urlopen(request, timeout=300) as response:
                        result = json.load(response)
                    responses.extend(result if isinstance(result, list) else [result])
                (output / f"{mode}-responses.json").write_text(json.dumps(responses))
                results.append([{key: response.get(key) for key in ("output_ids", "text")} |
                    {key: response["meta_info"].get(key) for key in
                     ("finish_reason", "output_token_logprobs", "output_top_logprobs")}
                    for response in responses])
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
    if args.qwen4 and not args.deterministic:
        # This CTest checks production resolution and successful traffic only.
        # Default Qwen4Exp is nondeterministic; output acceptance is a separate
        # gate.
        assert all(len(run) == 8 for run in results)
        print(f"automatic/explicit {args.expected_backend} selection and 16 responses pass; evidence: {output}")
        return
    assert results[0] == results[1], f"automatic/explicit mismatch; see {output}"
    print(f"8/8 automatic/explicit tokens and logprobs exact; evidence: {output}")


if __name__ == "__main__":
    main()
