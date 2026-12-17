"""Real serving retraction via a test-only worker; no production hook."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

def main():
    names = ["QVAC_GRID_TEST_RETRACTION_COMMAND", "QVAC_GRID_TEST_RETRACTION_PROMPT", "QVAC_GRID_TEST_OUTPUT"]
    if any(not os.environ.get(n) for n in names):
        print("QVAC_GRID_TEST_SKIPPED: missing retraction command/prompt/output")
        return 77
    out = Path(os.environ[names[2]]); out.mkdir(parents=True, exist_ok=False)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    save = lambda n, v: (out / n).write_text(json.dumps(v, indent=2) + "\n")
    binary = out / "bin"; binary.mkdir()
    for source, name in zip(sys.argv[1:3], ["qvac_grid_server", "qvac_grid_rank_worker"]):
        shutil.copy2(source, binary / name)
    original = json.loads(Path(os.environ[names[0]]).read_text())
    command = list(original["command"]); command[0] = str(binary / "qvac_grid_server")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
    command[command.index("--port") + 1] = str(port)
    if "--enable-metrics" not in command: command.append("--enable-metrics")
    assert command[command.index("--speculative-algorithm") + 1].lower() == "dspark"
    assert "--disable-cuda-graph" not in command
    world = int(command[command.index("--tp-size") + 1])
    base = json.loads(Path(os.environ[names[1]]).read_text())[:128]
    assert len(base) == 128 and len(set(base)) > 1
    first = list(dict.fromkeys(base))[:2]
    save("command.json", dict(command=command, world_size=world,
        test_worker_sha256=sha(binary / "qvac_grid_rank_worker"), server_sha256=sha(binary / "qvac_grid_server"),
        command_input_sha256=sha(os.environ[names[0]]), prompt_input_sha256=sha(os.environ[names[1]]),
        performance_qualification=False))
    url = f"http://127.0.0.1:{port}"
    def request(path, body=None, raw=False):
        req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as response:
            text = response.read().decode(); return text if raw else json.loads(text)
    def counter(text):
        return sum(float(v) for v in re.findall(
            r"^sglang:num_retracted_requests_total(?:\{[^\n]*\})?\s+([0-9.eE+\-]+)$", text, re.M))
    log = (out / "server.log").open("w")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    save("pids.json", dict(controller=os.getpid(), server=process.pid)); print("SERVER", process.pid, flush=True)
    completed = False
    try:
        started = time.monotonic()
        while True:
            assert process.poll() is None, ("startup exit", process.returncode)
            try: info = request("/server_info"); break
            except Exception:
                if time.monotonic() - started > 1800: raise TimeoutError("server startup")
                time.sleep(2)
        save("server-info.json", info)
        before = request("/metrics", raw=True); (out / "metrics-before.txt").write_text(before)
        pattern = "(yes|no)( (yes|no)){511}"
        def generate(index):
            body = dict(input_ids=[first[index]] + base[1:], sampling_params=dict(
                temperature=.7, top_k=10, top_p=.95, max_new_tokens=4096, regex=pattern))
            value = request("/generate", body); save(f"request-{index}.json", dict(request=body, response=value))
            assert "error" not in value and re.fullmatch(pattern, value["text"]), value
            assert value["meta_info"].get("spec_verify_ct", 0) > 0 and len(value["output_ids"]) > 128, value
            return value
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(generate, range(2)))
        after = request("/metrics", raw=True); (out / "metrics-after.txt").write_text(after)
        delta = counter(after) - counter(before); assert delta > 0, ("no actual scheduler retraction", delta)
        recovery = []
        for repeat in range(2):
            value = request("/generate", dict(input_ids=base * 4, sampling_params=dict(
                temperature=0, max_new_tokens=32, ignore_eos=True)))
            assert len(value["output_ids"]) == 32 and value["meta_info"].get("spec_verify_ct", 0) > 0
            if repeat: assert value["meta_info"].get("cached_tokens", 0) > 0, value
            recovery.append(value)
        save("recovery.json", recovery)
        events = [json.loads(line.split("RETRACTION_FIXTURE ", 1)[1])
            for line in (out / "server.log").read_text().splitlines() if "RETRACTION_FIXTURE " in line]
        required = {"capacity_denied_after_decode_growth", "real_release", "real_release_cleared_kv",
            "same_request_readmitted", "markov_counter_continued", "sampled_verify_draws_continued"}
        by_pid = {}
        for event in events: by_pid.setdefault(event["pid"], set()).add(event["event"])
        assert len(by_pid) == world and all(required <= v for v in by_pid.values()), by_pid
        save("result.json", dict(passed=True, actual_retraction_delta=delta, grammar_completed=2,
            output_lengths=[len(v["output_ids"]) for v in responses], recovery_lengths=[len(v["output_ids"]) for v in recovery],
            events=events, complete_rank_count=len(by_pid), performance_qualification=False))
        completed = True; print("REAL_RETRACTION_RESUME_PASS", delta, flush=True)
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try: process.wait(timeout=45)
            except subprocess.TimeoutExpired: os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=20)
        log.close(); save("exit.json", dict(server_returncode=process.returncode, completed=completed))
if __name__ == "__main__": sys.exit(main())
