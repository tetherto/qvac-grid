"""Live HTTP recordings: compare text, IDs, finishes and every usage chunk.

Record both servers with the same frozen request fixture, then run the registered
comparison. Transport identities/timestamps and unrelated runtime counters are
retained in the recordings and excluded from the semantic comparison.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request


def post(url, path, body):
    request = urllib.request.Request(url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            if body.get("stream"):
                chunks = []
                done = False
                for line in response:
                    if not line.startswith(b"data: "):
                        continue
                    value = line[6:].strip()
                    if value == b"[DONE]":
                        done = True
                    else:
                        chunks.append(json.loads(value))
                return dict(status=response.status, chunks=chunks, done=done)
            return dict(status=response.status, body=json.load(response))
    except urllib.error.HTTPError as error:
        return dict(status=error.code, body=json.load(error))


def view(value):
    if isinstance(value, list):
        return [view(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "error" in value:
        return value
    # Every compared generate field, with no accumulation/chunk collapse.
    if "meta_info" in value:
        meta = value["meta_info"]
        return dict(text=value.get("text"), output_ids=value.get("output_ids"),
                    meta_info={key: meta.get(key) for key in
                        ("finish_reason", "prompt_tokens", "completion_tokens",
                         "reasoning_tokens")})
    if "choices" in value:
        return dict(choices=[{key: choice[key] for key in
            ("index", "text", "message", "delta", "finish_reason", "matched_stop")
            if key in choice} for choice in value["choices"]],
            usage=value.get("usage"))
    return {key: view(item) for key, item in value.items()}


def compare(native, upstream):
    assert native["fixture"] == upstream["fixture"], "request fixtures differ"
    assert native["fixture"], "empty request fixture"
    names = [case["name"] for case in native["fixture"]]
    assert len(names) == len(set(names)), "duplicate request names"
    assert set(names) == set(native["responses"]), "missing requests"
    assert native["responses"].keys() == upstream["responses"].keys(), "coverage differs"
    failures = []
    for name, reference in upstream["responses"].items():
        actual = native["responses"][name]
        assert actual["status"] == reference["status"] == 200, f"{name}: request failed"
        if "chunks" in reference:
            assert reference["done"] and actual.get("done"), f"{name}: incomplete SSE"
            assert reference["chunks"] and actual.get("chunks"), f"{name}: empty SSE"
            assert not any("error" in chunk for chunk in
                           reference["chunks"] + actual["chunks"]), f"{name}: stream error"
        if view(actual) != view(reference):
            failures.append(name)
            print(json.dumps(dict(case=name, native=view(actual), upstream=view(reference)),
                             ensure_ascii=False))
    assert not failures, f"{len(failures)} HTTP mismatches: {failures}"
    print(f"{len(upstream['responses'])} exact HTTP sampling/stream-usage cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", metavar="URL")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--upstream", type=Path)
    args = parser.parse_args()
    if args.record:
        fixture = json.loads(args.fixture.read_text())
        responses = {}
        for case in fixture:
            # Reset radix state on both sides so cache accounting is reproducible.
            if case.get("flush", True):
                request = urllib.request.Request(args.record + "/flush_cache", data=b"{}",
                                                  headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=180) as response:
                    assert response.status == 200
                    response.read()
            responses[case["name"]] = post(args.record, case["path"], case["body"])
        args.output.write_text(json.dumps(dict(fixture=fixture, responses=responses),
                                         ensure_ascii=False, indent=2) + "\n")
        return 0
    native = args.native or os.environ.get("QVAC_GRID_TEST_SAMPLING_HTTP_NATIVE")
    upstream = args.upstream or os.environ.get("QVAC_GRID_TEST_SAMPLING_HTTP_UPSTREAM")
    if not native or not upstream:
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_SAMPLING_HTTP_NATIVE/UPSTREAM")
        return 77
    compare(json.loads(Path(native).read_text()), json.loads(Path(upstream).read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
