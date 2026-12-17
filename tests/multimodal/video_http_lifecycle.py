"""Replay a frozen upstream video corpus against an already running production server."""
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request


def output_ids(row):
    return row.get("output_ids") or [
        item[1] for item in row["meta_info"]["output_token_logprobs"]
    ]


def replay(url, fixture, output, *, record_reference=False):
    def request(path, body=None):
        req = urllib.request.Request(url + path,
            None if body is None else json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=900)
        except urllib.error.HTTPError as error:
            raise AssertionError(f"{path}: HTTP {error.code}: {error.read().decode()}") from error

    def call(path, body=None):
        with request(path, body) as response:
            data = response.read()
        # This control endpoint returns a plain-text acknowledgement. HTTP
        # status is sufficient; generation responses still require JSON.
        if path == "/flush_cache":
            return None
        return json.loads(data) if data else None

    corpus = json.loads(Path(fixture).read_text())
    cases = corpus["cases"]
    if not cases or not any(c["request"].get("video_data") for c in cases):
        raise ValueError("nonempty T video corpus required")
    records = []

    def save():
        Path(output).write_text(json.dumps(records, indent=2) + "\n")

    def check(actual, expected):
        rows = actual if isinstance(actual, list) else [actual]
        refs = expected if isinstance(expected, list) else [expected]
        if len(rows) != len(refs):
            raise AssertionError("ordered batch response count differs")
        for row, ref in zip(rows, refs):
            ids = output_ids(row)
            logs = row["meta_info"]["output_token_logprobs"]
            assert ids and ids == output_ids(ref), "output tokens differ from T"
            assert len(logs) == len(ids) and all(math.isfinite(x[0]) for x in logs)
            assert [x[1] for x in logs] == ids
            assert row["meta_info"]["prompt_tokens"] == ref["meta_info"]["prompt_tokens"], "prompt expansion differs from T"
            assert row["meta_info"]["completion_tokens"] == len(ids)

    for case in cases:
        # A flush and two identical replays exercise uncached processing and
        # reuse through the production radix/embedding paths with the same IDs.
        call("/flush_cache", {})
        references = case.setdefault("replays", {}) if record_reference else case.get("replays", {})
        for repeat in range(2):
            started = time.monotonic()
            actual = call("/generate", case["request"])
            records.append(dict(case=case["name"], repeat=repeat,
                seconds=time.monotonic()-started, response=actual))
            save()
            phase = "cold" if repeat == 0 else "warm"
            if record_reference:
                references[phase] = actual
            check(actual, references.get(phase, case["response"]))

        body = copy.deepcopy(case["request"])
        body["stream"] = True
        batched = isinstance(case["response"], list)
        count = len(case["response"]) if batched else 1
        final, arrivals = [None]*count, [[] for _ in range(count)]
        started = time.monotonic()
        with request("/generate", body) as response:
            for line in response:
                if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                    continue
                row = json.loads(line[6:])
                index = row.get("index", 0)
                if not isinstance(index, int) or not 0 <= index < count:
                    raise AssertionError("invalid ordered stream index")
                final[index] = row
                completed = row.get("meta_info", {}).get("completion_tokens", 0)
                if completed:
                    arrivals[index].append([time.monotonic()-started, completed])
        records.append(dict(case=case["name"], stream=True,
            seconds=time.monotonic()-started, response=final, arrivals=arrivals))
        save()
        assert all(final) and all(arrivals), "incomplete stream"
        actual = final if batched else final[0]
        if record_reference:
            references["stream"] = actual
        check(actual, references.get("stream", case["response"]))

    for case in corpus.get("chat", []):
        actual = call("/v1/chat/completions", case["request"])
        records.append(dict(case=case["name"], chat=True, response=actual))
        save()
        if record_reference:
            case["response"] = actual
        expected = case["response"]
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            assert actual["usage"][key] == expected["usage"][key], "video chat token counts differ from T"
        for row, ref in zip(actual["choices"], expected["choices"]):
            for key in ("role", "content", "reasoning_content"):
                assert row["message"].get(key) == ref["message"].get(key), "video chat continuation differs from T"
        assert len(actual["choices"]) == len(expected["choices"])

    # Cancel only this owned video request after its first generated token,
    # observe the terminal abort, then prove that ordinary serving recovers.
    case = next(c for c in cases if c["request"].get("video_data") and not isinstance(c["response"], list))
    body = copy.deepcopy(case["request"])
    body.update(rid="video-lifecycle-"+str(time.time_ns()), stream=True)
    body["sampling_params"]["max_new_tokens"] = 512
    aborted = False
    with request("/generate", body) as response:
        sent = False
        for line in response:
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            row = json.loads(line[6:])
            if not sent and row.get("meta_info", {}).get("completion_tokens", 0):
                call("/abort_request", dict(rid=body["rid"]))
                sent = True
            reason = row.get("meta_info", {}).get("finish_reason")
            if isinstance(reason, dict) and reason.get("type") == "abort":
                aborted = True
    records.append(dict(case="cancel", sent=sent, aborted=aborted))
    save()
    assert sent and aborted, "video cancellation did not reach a terminal abort"
    actual = call("/generate", case["request"])
    records.append(dict(case="after-cancel", response=actual))
    save()
    if record_reference:
        corpus["after_cancel"] = actual
        Path(fixture).write_text(json.dumps(corpus, indent=2) + "\n")
    check(actual, corpus.get("after_cancel", case["response"]))
    print(f"PASS video HTTP lifecycle: {len(cases)} exact T cases, repeats, ordered streams, cancel and recovery")


def main():
    url = os.environ.get("QVAC_GRID_TEST_VIDEO_HTTP_URL", "").rstrip("/")
    fixture = os.environ.get("QVAC_GRID_TEST_VIDEO_HTTP_FIXTURE", "")
    output = os.environ.get("QVAC_GRID_TEST_VIDEO_HTTP_RESULT", "")
    if not url or not fixture or not Path(fixture).is_file() or not output:
        print("QVAC_GRID_TEST_SKIPPED: production video URL, frozen T corpus and result path required")
        return 77
    replay(url, fixture, output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
