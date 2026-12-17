#!/usr/bin/env python3
"""SGLang-vs-native traffic parity: one run, both servers, one verdict.

Development/CI tool (the CTest qvac_grid_qwen3_5_traffic_parity runs it).
The two servers never run at the same time, since only one fits in memory:

  1. start the reference server (serve_upstream.sh) with its defaults;
  2. record drive_traffic.py against it and read the random_seed it chose
     from /server_info;
  3. stop it and wait until every process in its session has exited;
  4. start qvac_grid_server with --random-seed <that seed>, the reference
     server's resolved --max-mamba-cache-size and --prefill-decode-interval,
     and --disable-model-defaults (both servers take only the flags given here);
  5. record drive_traffic.py against it, stop it;
  6. compare_traffic.py: every case must be identical except the ones where
     the reference server itself is not deterministic (--allow).

Exit status 0 when parity holds. Uses only the standard library, so it runs
with any Python 3.10+; the reference server runs from --upstream-venv.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Cases where the reference server is not reproducible across processes:
# penalizer order and n>1 arrival timing.
UPSTREAM_NONDETERMINISTIC = ("sample3", "completions_n2")
# Speculative runs: sample3's verify-step count differs, shifting sample4's random stream.
SPECULATIVE_NONDETERMINISTIC = ("sample4",)


def get_json(url: str, timeout: float = 10):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError, http.client.HTTPException):
        return False


def tail(path: Path, lines: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


def start(command: list[str], log: Path, env: dict | None = None) -> subprocess.Popen:
    print("+", " ".join(command), flush=True)
    # Rank workers create a separate process group within this session.
    with open(log, "w") as handle:
        return subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)


def wait_healthy(process: subprocess.Popen, url: str, log: Path, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with {process.returncode}:\n{tail(log)}")
        if healthy(url):
            return
        time.sleep(5)
    raise RuntimeError(f"server not healthy after {timeout:.0f}s:\n{tail(log)}")


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def session_groups(session: int) -> set[int]:
    """Live groups in a launched server's session, including orphaned ranks."""
    proc = Path("/proc")
    if not proc.is_dir():
        return {session} if group_alive(session) else set()
    groups = set()
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            # comm can contain spaces and parentheses. Fields after it start
            # with state, ppid, pgrp and session; zombies hold no GPU context.
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[3]) == session and fields[0] != "Z":
                groups.add(int(fields[2]))
        except (OSError, ValueError, IndexError):
            continue  # The process may exit between enumeration and read.
    return groups


def stop(process: subprocess.Popen, grace: float = 120) -> None:
    session = process.pid  # start_new_session=True; never signal our session.
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 30)):
        groups = session_groups(session)
        if not groups:
            break
        deadline = time.monotonic() + wait
        signaled = set()
        while groups:
            for pgid in groups - signaled:
                try:
                    os.killpg(pgid, sig)
                except ProcessLookupError:
                    pass
                signaled.add(pgid)
            process.poll()
            if time.monotonic() >= deadline:
                break
            time.sleep(min(.1, max(0, deadline - time.monotonic())))
            groups = session_groups(session)
    process.poll()
    if session_groups(session):
        raise RuntimeError(f"server session {session} survived SIGKILL")


def drive(url: str, output: Path, max_running: int | None,
          batch_request_mode: str = "concurrent", prompt_token_file: Path | None = None,
          cases: list[str] | None = None) -> None:
    command = [sys.executable, str(HERE / "drive_traffic.py"), "--url", url,
               "--output", str(output), "--batch-request-mode", batch_request_mode]
    for case in cases or []:
        command += ["--case", case]
    if prompt_token_file:
        command += ["--prompt-token-file", str(prompt_token_file)]
    if max_running:
        command += ["--max-running", str(max_running)]
    subprocess.run(command, check=True)


def matched_native_args(info: dict, supplied: list[str]) -> list[str]:
    """Carry the reference's resolved pool and scheduling settings to native."""
    result = list(supplied)
    states = (info.get("internal_states") or [{}])[0]
    slots = states.get("max_mamba_cache_size") or info.get("max_mamba_cache_size")
    settings = {"--max-mamba-cache-size": slots,
                "--prefill-decode-interval": info.get("prefill_decode_interval")}
    # Allocator/weight residency differs between runtimes. Compare the same
    # effective KV capacity, including when the reference server auto-sized
    # its pool.
    tokens = states.get("max_total_num_tokens") or info.get("max_total_num_tokens")
    if tokens is not None and tokens > 0:
        settings["--max-total-tokens"] = tokens
    for flag, value in settings.items():
        if value is not None and not any(a == flag or a.startswith(flag + "=") for a in result):
            result += [flag, str(value)]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream-venv", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--server", required=True, type=Path, help="qvac_grid_server")
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--upstream-port", type=int, default=30000)
    parser.add_argument("--native-port", type=int, default=30100)
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--batch-request-mode", choices=("concurrent", "atomic"),
                        default="concurrent")
    parser.add_argument("--upstream-arg", action="append", default=[],
                        help="extra upstream launch_server argument; repeatable")
    parser.add_argument("--package", type=Path,
                        help="kernel package directory: its serving.json supplies the server "
                             "arguments of its reference run (server_args, passed to both "
                             "servers) and the running-request limit the traffic uses")
    parser.add_argument("--native-arg", action="append", default=[],
                        help="extra qvac_grid_server argument; repeatable")
    parser.add_argument("--prompt-token-file", type=Path,
                        help="Use the same normal-prose token fixture on both servers")
    parser.add_argument("--repeat-upstream-case", action="append", default=[],
                        help="Repeat a case before stopping upstream to check run-to-run stability")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    max_running = None
    if args.package:
        serving = json.loads((args.package / "serving.json").read_text())
        args.upstream_arg = [*serving.get("server_args", []), *args.upstream_arg]
        args.native_arg = [*serving.get("server_args", []), *args.native_arg]
        max_running = serving.get("max_running_requests")

    upstream_url = f"http://127.0.0.1:{args.upstream_port}"
    native_url = f"http://127.0.0.1:{args.native_port}"
    for url in (upstream_url, native_url):
        if healthy(url):
            print(f"{url} is already serving; stop it first", file=sys.stderr)
            return 1

    upstream = start([str(HERE / "serve_upstream.sh"), str(args.upstream_venv), str(args.model),
                      str(args.upstream_port), str(args.out / "upstream"), *args.upstream_arg],
                     args.out / "upstream-launcher.log",
                     # The reference server runs as it does outside the test
                     # (CTest sets the native runtime-boundary variable for
                     # every test).
                     env={k: v for k, v in os.environ.items() if k != "CUDA_DISABLE_PTX_JIT"})
    try:
        wait_healthy(upstream, upstream_url, args.out / "upstream" / "server.log",
                     args.startup_timeout)
        info = get_json(upstream_url + "/server_info")
        (args.out / "server-info-upstream.json").write_text(json.dumps(info, indent=2) + "\n")
        seed = info["random_seed"]
        # The top-level fields are the launch arguments; the values the
        # reference server resolved from its free memory are in the scheduler's
        # internal state.
        states = (info.get("internal_states") or [{}])[0]
        # The traffic's batch sizes stop at the reference server's effective
        # limit, so no batch queues (queued requests join running batches by
        # arrival time).
        max_running = (max_running or states.get("effective_max_running_requests_per_dp")
                       or info.get("max_running_requests"))
        # Like for like: native serves with the recurrent pool the reference
        # server sized (and so its max_running_requests and decode graph
        # buckets, which decide padding and sampler draws).
        args.native_arg = matched_native_args(info, args.native_arg)
        # The reference server has no per-model catalog
        # (configs/model_defaults); with it, native would serve other flags (for
        # example NEXTN on H100).
        if "--disable-model-defaults" not in args.native_arg:
            args.native_arg.append("--disable-model-defaults")
        print(f"upstream random_seed={seed}", flush=True)
        drive(upstream_url, args.out / "traffic-upstream.json", max_running, args.batch_request_mode,
              args.prompt_token_file)
        if args.repeat_upstream_case:
            drive(upstream_url, args.out / "traffic-upstream-repeat.json", max_running,
                  args.batch_request_mode, args.prompt_token_file, args.repeat_upstream_case)
    finally:
        stop(upstream)

    native_log = args.out / "native-server.log"
    native = start([str(args.server), "--model", str(args.model), "--artifacts",
                    str(args.artifacts), "--port", str(args.native_port),
                    "--random-seed", str(seed), *args.native_arg], native_log)
    try:
        wait_healthy(native, native_url, native_log, args.startup_timeout)
        (args.out / "server-info-native.json").write_text(
            json.dumps(get_json(native_url + "/server_info"), indent=2) + "\n")
        drive(native_url, args.out / "traffic-native.json", max_running, args.batch_request_mode,
              args.prompt_token_file)
    finally:
        stop(native)

    compare = [sys.executable, str(HERE / "compare_traffic.py"),
               str(args.out / "traffic-upstream.json"), str(args.out / "traffic-native.json")]
    speculative = any(a.split("=", 1)[0] == "--speculative-algorithm" for a in args.upstream_arg)
    for case in UPSTREAM_NONDETERMINISTIC + (SPECULATIVE_NONDETERMINISTIC if speculative else ()):
        compare += ["--allow", case]
    return subprocess.run(compare).returncode


if __name__ == "__main__":
    sys.exit(main())
