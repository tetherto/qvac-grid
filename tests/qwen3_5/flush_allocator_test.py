"""Idle /flush_cache keeps the CUDA allocator cache and preserves model outputs.

The flush resets the cache pools but keeps the caching allocator's free
blocks, so the next prefill does not pay cudaMalloc again (docs/RUNNING.md,
"Cache reporting and flush").
"""
import json
import subprocess
import sys
import time
import urllib.request

server, model, artifacts = sys.argv[1:4]
port = 30189
url = f"http://127.0.0.1:{port}"


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        raw = response.read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw.decode()


def memory():
    # CUDA_VISIBLE_DEVICES is set by the test launcher; use its physical GPU.
    import os
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return int(subprocess.check_output([
        "nvidia-smi", "--id=" + gpu, "--query-gpu=memory.used",
        "--format=csv,noheader,nounits"], text=True).strip())


command = [server, "--model", model, "--artifacts", artifacts,
           "--tp-size", "1", "--host", "127.0.0.1", "--port", str(port),
           "--context-length", "16384", "--max-total-tokens", "32768",
           "--max-running-requests", "4", "--max-mamba-cache-size", "8",
           "--max-prefill-tokens", "16384", "--chunked-prefill-size", "8192",
           "--attention-backend", "flashinfer", "--linear-attn-backend", "triton",
           "--linear-attn-prefill-backend", "triton",
           "--disable-cuda-graph", "--disable-radix-cache", "--skip-server-warmup"]
process = subprocess.Popen(command)
try:
    for _ in range(240):
        if process.poll() is not None:
            raise RuntimeError("Server exited before readiness")
        try:
            request("/v1/models")
            break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError("Server readiness timeout")
    body = {"input_ids": [9419] * 8193,
            "sampling_params": {"temperature": 0, "max_new_tokens": 2, "ignore_eos": True}}
    first = request("/generate", body)["output_ids"]
    before = memory()
    request("/flush_cache", {})
    after = memory()
    if before - after >= 512:
        raise AssertionError(f"Idle flush released the allocator cache: {before} -> {after} MiB")
    second = request("/generate", body)["output_ids"]
    if first != second:
        raise AssertionError("Model output changed after allocator/cache flush")
    print(f"released_mib={before-after} before={before} after={after}\nstatus=pass")
finally:
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
