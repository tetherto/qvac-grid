"""Replay an NGRAM HTTP fixture recorded from SGLang, preserving request partitions."""
import json
import os
import math
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

TARGET = SGLANG_COMMIT


def main():
    url = os.environ.get("QVAC_GRID_TEST_NGRAM_URL")
    fixture = os.environ.get("QVAC_GRID_TEST_NGRAM_FIXTURE")
    output = os.environ.get("QVAC_GRID_TEST_NGRAM_RESULT")
    record = os.environ.get("QVAC_GRID_TEST_NGRAM_RECORD") == "1"
    if not url or not fixture or not Path(fixture).is_file() or not output:
        print("QVAC_GRID_TEST_SKIPPED: NGRAM server, T fixture and result path required")
        return 77
    data = json.loads(Path(fixture).read_text())
    if data["upstream_commit"] != TARGET or not data["cases"]:
        raise ValueError("NGRAM fixture must contain requests recorded from T")

    def request(path, body=None):
        payload = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url.rstrip("/") + path, payload,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as response:
            value = response.read()
        try:
            return json.loads(value)
        except ValueError:
            return value.decode()

    info = request("/server_info")
    if info.get("speculative_algorithm") != "NGRAM":
        raise ValueError("NGRAM serving test requires an NGRAM server")

    def tokens(row):
        return row.get("output_ids") or [
            value[1] for value in row.get("meta_info", {}).get("output_token_logprobs", [])]

    def flush():
        # An abort acknowledges cancellation before the scheduler retires its
        # outstanding forward. Both engines refuse flush while that work lives.
        deadline = time.monotonic() + 60
        while True:
            try:
                return request("/flush_cache", {})
            except urllib.error.HTTPError as error:
                if error.code != 400 or time.monotonic() >= deadline:
                    raise
                time.sleep(.1)

    def cancel(case):
        body = dict(case["request"], stream=True)
        if not body.get("rid"):
            raise ValueError("cancellation fixture requires an explicit rid")
        req = urllib.request.Request(url.rstrip("/") + "/generate",
            json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if tokens(event):
                    request("/abort_request", {"rid": body["rid"]})
                    flush()
                    return {"cancelled_after_tokens": len(tokens(event))}
        raise RuntimeError("stream ended before cancellation: " + case["name"])

    records = []
    for case in data["cases"]:
        if case.get("flush", True):
            flush()
        if case.get("action") == "cancel":
            actual = cancel(case)
            records.append(dict(name=case["name"], exact=True, response=actual))
            if record:
                case["response"] = actual
            Path(output).write_text(json.dumps(data if record else records, indent=2) + "\n")
            continue
        if case.get("action") == "corpus":
            try:
                response = request(case["path"], case.get("request"))
                actual = dict(status=200, body=response)
            except urllib.error.HTTPError as error:
                actual = dict(status=error.code, body=json.loads(error.read()))
            expected = actual if record else case["response"]
            exact = actual == expected
            records.append(dict(name=case["name"], exact=exact, response=actual))
            if record:
                case["response"] = actual
            Path(output).write_text(json.dumps(data if record else records, indent=2) + "\n")
            if not exact:
                raise RuntimeError("NGRAM corpus control mismatch: " + case["name"] + ": " + str(actual))
            continue
        actual = request("/generate", case["request"])
        expected = actual if record else case["response"]
        rows = actual if isinstance(actual, list) else [actual]
        reference = expected if isinstance(expected, list) else [expected]
        exact = len(rows) == len(reference) and all(
            tokens(a) and tokens(a) == tokens(b) for a, b in zip(rows, reference))
        for a, b in zip(rows, reference):
            meta, ref = a.get("meta_info", {}), b.get("meta_info", {})
            if case.get("check_finish"):
                exact &= meta.get("finish_reason") == ref.get("finish_reason")
            if case.get("check_logprobs"):
                logs, expected_logs = meta.get("output_token_logprobs", []), ref.get("output_token_logprobs", [])
                exact &= len(logs) == len(tokens(a)) == len(expected_logs)
                exact &= all(math.isfinite(x[0]) and abs(x[0] - y[0]) <= .05
                             for x, y in zip(logs, expected_logs))
        records.append(dict(name=case["name"], exact=exact, response=actual))
        if record:
            case["response"] = actual
        Path(output).write_text(json.dumps(data if record else records, indent=2) + "\n")
        if not exact:
            raise RuntimeError("NGRAM token mismatch: " + case["name"])
    print(f"{'RECORDED T NGRAM' if record else 'PASS NGRAM T literal token parity'}: {len(records)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
