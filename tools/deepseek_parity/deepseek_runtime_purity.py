#!/usr/bin/env python3
"""Trace the native DeepSeek server and reject serving-time compilation."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# One strace -ff execve line: the executable, its argv array and the return
# value ("= 0" on success, "= -1 ENOENT (...)" on failure).
EXECVE = re.compile(
    r'^execve\("(?:[^"\\]|\\.)*"(?:\.\.\.)?, '
    r'\[((?:"(?:[^"\\]|\\.)*"(?:\.\.\.)?(?:, )?)*)\]'
    r'.*\)\s*=\s*(-?\d+)(?:\s|$)'
)
ARGUMENT = re.compile(r'"((?:[^"\\]|\\.)*)"')
FORK = re.compile(r"^(?:clone3?|vfork|fork)\(.*\)\s*=\s*(\d+)")


def is_sidecar_exec(line: str, script: Path) -> bool:
    """A successful execve whose script argument (argv[1], after the Python
    interpreter in argv[0]) is the compile sidecar script."""
    match = EXECVE.match(line)
    if match is None or match.group(2) != "0":
        return False
    argv = ARGUMENT.findall(match.group(1))
    if len(argv) < 2:
        return False
    try:
        return Path(argv[1]).resolve() == script
    except (OSError, RuntimeError):
        return False


def build_nvrtc_interceptor(run: Path) -> tuple[Path, Path]:
    source = run / "nvrtc_intercept.c"
    library = run / "libnvrtc_intercept.so"
    marker = run / "nvrtc-called"
    source.write_text(
        """
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>
static void record(void) {
  const char *path = getenv("QVAC_GRID_NVRTC_MARKER");
  if (!path) return;
  int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0600);
  if (fd >= 0) { (void)write(fd, "called\\n", 7); (void)close(fd); }
}
int nvrtcCreateProgram(void **p, const char *s, const char *n, int h,
                       const char *const *hs, const char *const *ns) {
  (void)p; (void)s; (void)n; (void)h; (void)hs; (void)ns;
  record();
  return 1;
}
int nvrtcCompileProgram(void *p, int n, const char *const *o) {
  (void)p; (void)n; (void)o;
  record();
  return 1;
}
"""
    )
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-O2", str(source), "-o", str(library)],
        check=True,
    )
    return library, marker


def request(host: str, port: int, method: str, path: str, body=None):
    connection = http.client.HTTPConnection(host, port, timeout=60)
    payload = None if body is None else json.dumps(body).encode()
    headers = {} if payload is None else {"Content-Type": "application/json"}
    connection.request(method, path, payload, headers)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, data


def wait_ready(process: subprocess.Popen, host: str, port: int, timeout: float):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with status {process.returncode}")
        try:
            status, _ = request(host, port, "GET", "/ready")
            if status == 200:
                return
        except OSError:
            pass
        time.sleep(0.2)
    raise TimeoutError("server readiness timed out")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--output", default="")
    parser.add_argument(
        "--sidecar-script",
        default=os.environ.get(
            "QVAC_GRID_TRITON_COMPILE_SCRIPT",
            str(REPO / "tools" / "aot" / "triton_compile_sidecar.py"),
        ),
        help="the compile sidecar script the server starts (its process tree "
             "is exempt from the exec checks)",
    )
    args = parser.parse_args()
    sidecar_script = Path(args.sidecar_script).expanduser().resolve()

    root = Path(tempfile.gettempdir())
    run = Path(args.output).expanduser() if args.output else (
        root / f"deepseek-purity-{int(time.time())}"
    )
    run.mkdir(parents=True, exist_ok=False)
    trace_prefix = run / "strace"
    log_path = run / "server.log"
    interceptor, nvrtc_marker = build_nvrtc_interceptor(run)
    command = [
        "strace", "-ff", "-yy", "-s", "4096",
        "-e", "trace=process,file",
        "-o", str(trace_prefix),
        str(Path(args.server).expanduser().resolve()),
        "--model", str(Path(args.model).expanduser().resolve()),
        "--artifacts", str(Path(args.artifacts).expanduser().resolve()),
        "--host", args.host,
        "--port", str(args.port),
        "--tp-size", "4",
        "--context-length", "262144",
        "--max-total-tokens", "1049600",
        "--max-running-requests", "4",
        "--max-prefill-tokens", "16384",
        "--chunked-prefill-size", "16384",
        "--mem-fraction-static", "0.90",
        "--enable-mixed-chunk",
        "--cuda-graph-batch-sizes", "1,2,3,4",
        "--cache-policy", "radix",
        "--speculative-algorithm", "dspark",
        "--speculative-num-draft-tokens", "5",
    ]
    environment = os.environ.copy()
    environment.update(
        CUDA_VISIBLE_DEVICES=args.devices,
        CUDA_DISABLE_PTX_JIT="1",
        TMPDIR=str(root),
        QVAC_GRID_AOT_TRACE="1",
        QVAC_GRID_NVRTC_MARKER=str(nvrtc_marker),
        LD_PRELOAD=(
            str(interceptor) + (
                ":" + environment["LD_PRELOAD"]
                if environment.get("LD_PRELOAD") else ""
            )
        ),
    )
    if not environment.get("QVAC_GRID_CUTE_DSL_RUNTIME"):
        cute_runtime = (
            Path.home() / ".local/lib/python3.10/site-packages/"
            "nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so"
        )
        if cute_runtime.exists():
            environment["QVAC_GRID_CUTE_DSL_RUNTIME"] = str(cute_runtime)
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT,
            env=environment, start_new_session=True,
        )
        request_evidence = []
        try:
            wait_ready(process, args.host, args.port, args.startup_timeout)
            bodies = [
                {
                    "input_ids": [9419] * 257,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 32,
                        "ignore_eos": True,
                    },
                },
                {
                    "input_ids": [9419] * 257,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 8,
                        "ignore_eos": True,
                    },
                },
                {
                    "input_ids": [9419] * 33,
                    "sampling_params": {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "max_new_tokens": 8,
                        "ignore_eos": True,
                    },
                },
                {
                    "input_ids": [9419] * 33,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 8,
                        "ignore_eos": True,
                        "regex": "[A-Za-z ]+",
                    },
                },
            ]
            for body in bodies:
                started = time.monotonic()
                status, payload = request(
                    args.host, args.port, "POST", "/generate", body
                )
                elapsed = time.monotonic() - started
                if status != 200:
                    raise RuntimeError(
                        "generation returned "
                        f"{status}: {payload.decode(errors='replace')}"
                    )
                decoded = json.loads(payload)
                output_ids = decoded.get("output_ids", [])
                request_evidence.append(
                    {
                        "prompt_tokens": len(body["input_ids"]),
                        "requested_output_tokens":
                            body["sampling_params"]["max_new_tokens"],
                        "temperature": body["sampling_params"]["temperature"],
                        "constrained": "regex" in body["sampling_params"],
                        "elapsed_seconds": elapsed,
                        "output_tokens": len(output_ids),
                        "output_ids_sha256": hashlib.sha256(
                            json.dumps(output_ids, separators=(",", ":")).encode()
                        ).hexdigest(),
                    }
                )
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=20)

    forbidden_exec = (
        "python", "nvcc", "ptxas", "clang", "gcc", "g++", "cc1",
        "cmake", "ninja",
    )
    violations = []
    if nvrtc_marker.exists():
        violations.append("NVRTC API was called during native serving")
    traces = sorted(run.glob("strace.*"))
    # The compile sidecar (tools/aot/triton_compile_sidecar.py) runs Python
    # and the kernel compilers by design, in its own process tree; the server
    # and its rank workers must not. Exempt that subtree only: in the process
    # that execs the sidecar, the lines from its successful execve of the
    # sidecar script on, and the processes it forks from then on, with their
    # descendants. Everything else, failed exec attempts included, is
    # checked.
    children: dict[str, list[tuple[int, str]]] = {}
    sidecar_exec_line: dict[str, int] = {}
    for trace in traces:
        pid = trace.name.rsplit(".", 1)[-1]
        for number, line in enumerate(
            trace.read_text(errors="replace").splitlines(), 1
        ):
            forked = FORK.match(line)
            if forked:
                children.setdefault(pid, []).append((number, forked.group(1)))
            if pid not in sidecar_exec_line and is_sidecar_exec(line, sidecar_script):
                sidecar_exec_line[pid] = number
    # pid -> first exempt line of its trace (1: the whole trace).
    exempt: dict[str, int] = dict(sidecar_exec_line)
    pending = [
        child
        for pid, start in sidecar_exec_line.items()
        for number, child in children.get(pid, [])
        if number > start
    ]
    while pending:
        pid = pending.pop()
        if exempt.get(pid) != 1:
            exempt[pid] = 1
            pending.extend(child for _, child in children.get(pid, []))
    for trace in traces:
        first_exempt = exempt.get(trace.name.rsplit(".", 1)[-1])
        for number, line in enumerate(
            trace.read_text(errors="replace").splitlines(), 1
        ):
            if first_exempt is not None and number >= first_exempt:
                break
            lowered = line.lower()
            # Match the executable's name only: the rest of the line holds
            # arguments and addresses (0x7ffcc1..., for example, contains "cc1").
            executed = re.search(r'execve\("([^"]*)"', lowered)
            if executed and any(
                name in Path(executed.group(1)).name for name in forbidden_exec
            ):
                violations.append(f"{trace.name}:{number}: forbidden exec: {line}")
            if (".ptx\"" in lowered or ".ptx<" in lowered) and (
                "open" in lowered or "stat" in lowered
            ):
                violations.append(f"{trace.name}:{number}: PTX access: {line}")

    artifact_ids = []
    graph_telemetry = []
    for line in log_path.read_text(errors="replace").splitlines():
        marker = "QVAC_GRID_AOT_ARTIFACT id="
        if line.startswith(marker):
            artifact_ids.append(line[len(marker):].split(" ", 1)[0])
        if line.startswith("DeepSeek graph request="):
            graph_telemetry.append(line)
    report = {
        "command": command,
        "environment": {
            "CUDA_VISIBLE_DEVICES": args.devices,
            "CUDA_DISABLE_PTX_JIT": "1",
            "TMPDIR": str(root),
        },
        "model": str(Path(args.model).expanduser().resolve()),
        "manifest": str(Path(args.artifacts).expanduser().resolve()),
        "trace_sha256": {path.name: sha256(path) for path in traces},
        "compile_sidecar_script": str(sidecar_script),
        "compile_sidecar_pids": sorted(exempt, key=int),
        "loaded_artifact_ids": sorted(set(artifact_ids)),
        "production_paths_outside_manifest": [
            "LibTorch embedding and BF16 dense linears",
            "LibTorch sampling, penalties, sorting, RNG, and logprobs",
            "cuBLAS router for rows greater than 16",
            "LibTorch routed-expert pointwise operations",
            "NCCL fallback collectives",
        ],
        "graph_telemetry": graph_telemetry,
        "requests": request_evidence,
        "violations": violations,
        "passed": not violations,
    }
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(run / "report.json"), **report}))
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
