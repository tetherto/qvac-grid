"""/v1/responses live HTTP recordings: compare output items, usage, typed SSE
events and error envelopes with the SGLang server.

Record both servers (same checkpoint, same flags, greedy requests) with the
frozen fixture, then run the registered comparison:

  python responses_http_differential.py --record http://127.0.0.1:30000 \
      --fixture responses-http-fixture.json --output native.json
  QVAC_GRID_TEST_RESPONSES_HTTP_NATIVE=native.json \
  QVAC_GRID_TEST_RESPONSES_HTTP_UPSTREAM=upstream.json ctest -R responses_http

Generated identifiers (resp_, msg_, rs_, fc_, ctc_, call_) are compared by
shape and by where they repeat, created_at is ignored, encrypted reasoning
is compared by the trace it decodes to, and logprob values within 0.1.
Pydantic validation messages are compared by status, type and param only.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request
import zlib

ID = re.compile(r"^(resp|msg|rs|fc|ctc|call)_([0-9a-f]+)$")
REASONING_PREFIX = "sglang-reasoning-v1."


def send(url, case):
    method = case.get("method", "POST")
    data = None
    if method == "POST":
        data = case["raw"].encode() if "raw" in case else json.dumps(case["body"]).encode()
    request = urllib.request.Request(url + case["path"], data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            if case.get("body", {}).get("stream"):
                return dict(status=response.status, events=read_events(response))
            return dict(status=response.status, body=json.load(response))
    except urllib.error.HTTPError as error:
        return dict(status=error.code, body=json.load(error))


def read_events(response):
    events, name = [], None
    for raw in response:
        line = raw.decode().rstrip("\r\n")
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            value = line[6:]
            events.append(dict(event=name, data="[DONE]" if value == "[DONE]" else json.loads(value)))
            name = None
    return events


def decoded_reasoning(blob):
    if not isinstance(blob, str) or not blob.startswith(REASONING_PREFIX):
        return blob
    payload = blob[len(REASONING_PREFIX):]
    return "<trace:" + zlib.decompress(base64.urlsafe_b64decode(payload)).decode() + ">"


def view(value, ids):
    if isinstance(value, list):
        return [view(item, ids) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key == "created_at":
                item = "<time>"
            elif key == "encrypted_content":
                item = decoded_reasoning(item)
            out[key] = view(item, ids)
        return out
    if isinstance(value, str) and (match := ID.match(value)):
        label = ids.setdefault(value, f"{match[1]}_{len(match[2])}hex_{len(ids)}")
        return label
    return value


def differences(native, upstream, path="$"):
    """Paths where the views differ; logprob values match within 0.1."""
    if isinstance(native, dict) and isinstance(upstream, dict):
        if list(native) != list(upstream):
            return [f"{path}: keys {list(native)} != {list(upstream)}"]
        return [d for key in native for d in differences(native[key], upstream[key], f"{path}.{key}")]
    if isinstance(native, list) and isinstance(upstream, list):
        if len(native) != len(upstream):
            return [f"{path}: length {len(native)} != {len(upstream)}"]
        return [d for i, (a, b) in enumerate(zip(native, upstream))
                for d in differences(a, b, f"{path}[{i}]")]
    if path.endswith(".logprob") and isinstance(native, float) and isinstance(upstream, float):
        return [] if abs(native - upstream) <= 0.1 else [f"{path}: {native} != {upstream}"]
    return [] if native == upstream and type(native) is type(upstream) else [
        f"{path}: {json.dumps(native, ensure_ascii=False)[:200]} != "
        f"{json.dumps(upstream, ensure_ascii=False)[:200]}"]


def case_view(case, recorded):
    ids = {}
    if case.get("compare") == "error_shape":
        error = recorded["body"]["error"]
        return dict(status=recorded["status"],
                    error={key: error.get(key) for key in ("type", "param", "code")})
    if "events" in recorded:
        for event in recorded["events"]:
            assert event["data"] != "[DONE]", "Responses streams carry no [DONE]"
            assert event["event"] == event["data"]["type"], "event name must match its type"
        return dict(status=recorded["status"],
                    events=[view(event["data"], ids) for event in recorded["events"]])
    return dict(status=recorded["status"], body=view(recorded["body"], ids))


def compare(native, upstream):
    assert native["fixture"] == upstream["fixture"], "request fixtures differ"
    names = [case["name"] for case in native["fixture"]]
    assert names and len(names) == len(set(names)), "empty or duplicate request names"
    assert set(names) == set(native["responses"]) == set(upstream["responses"]), "coverage differs"
    failures = []
    for case in native["fixture"]:
        name = case["name"]
        found = differences(case_view(case, native["responses"][name]),
                            case_view(case, upstream["responses"][name]))
        if found:
            failures.append(name)
            print(json.dumps(dict(case=name, differences=found[:20]), ensure_ascii=False))
    assert not failures, f"{len(failures)} /v1/responses mismatches: {failures}"
    print(f"{len(names)} /v1/responses cases match upstream")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", metavar="URL")
    parser.add_argument("--fixture", type=Path,
                        default=Path(__file__).with_name("responses-http-fixture.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--only", help="record only this case")
    parser.add_argument("--native", type=Path)
    parser.add_argument("--upstream", type=Path)
    args = parser.parse_args()
    if args.record:
        fixture = json.loads(args.fixture.read_text())
        responses = {}
        for case in fixture:
            if args.only and case["name"] != args.only:
                continue
            # Reset the radix cache so cached_tokens is reproducible.
            flush = urllib.request.Request(args.record + "/flush_cache", data=b"{}",
                                           headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(flush, timeout=180) as response:
                response.read()
            responses[case["name"]] = send(args.record, case)
            print(case["name"], responses[case["name"]]["status"], flush=True)
        args.output.write_text(json.dumps(dict(fixture=fixture, responses=responses),
                                          ensure_ascii=False, indent=1) + "\n")
        return 0
    native = args.native or os.environ.get("QVAC_GRID_TEST_RESPONSES_HTTP_NATIVE")
    upstream = args.upstream or os.environ.get("QVAC_GRID_TEST_RESPONSES_HTTP_UPSTREAM")
    if not native or not upstream:
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_RESPONSES_HTTP_NATIVE/UPSTREAM")
        return 77
    compare(json.loads(Path(native).read_text()), json.loads(Path(upstream).read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
