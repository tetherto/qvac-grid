"""Compare frozen /generate prefill-only and parallel-sampling receipts.

Record each side with identical requests and cache resets. Keep raw responses;
compare output shape, text, IDs, finish/usage, logprobs and radix-hit counts.
Transport IDs/timestamps and existing optional metadata differences are excluded.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import urllib.request

from sampling_fields_http_differential import post


META_FIELDS = (
    "finish_reason", "prompt_tokens", "completion_tokens", "reasoning_tokens",
    "cached_tokens", "weight_version", "weight_versions",
    "input_token_logprobs", "input_top_logprobs", "output_token_logprobs",
    "output_top_logprobs",
)


def view(value):
    if isinstance(value, list):
        return [view(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "meta_info" in value:
        return dict(text=value["text"], output_ids=value["output_ids"],
                    meta_info={key: value["meta_info"][key] for key in META_FIELDS
                               if key in value["meta_info"]},
                    index=value.get("index"))
    if "choices" in value:
        return dict(choices=[{key: choice[key] for key in
            ("index", "text", "message", "delta", "finish_reason", "logprobs")
            if key in choice} for choice in value["choices"]], usage=value.get("usage"))
    return {key: view(item) for key, item in value.items()}


def stream_view(receipt):
    """Independent choices can interleave; each choice's chunks stay ordered."""
    result = view(receipt)
    if "chunks" not in result:
        return result
    choices, trailing = {}, []
    for chunk in result.pop("chunks"):
        if "index" in chunk:
            choices.setdefault(chunk["index"], []).append(chunk)
        elif chunk.get("choices"):
            assert len(chunk["choices"]) == 1, chunk
            index = chunk["choices"][0]["index"]
            choices.setdefault(index, []).append(chunk)
        else:
            trailing.append(chunk)
    result["choices"] = choices
    result["trailing"] = trailing
    return result


def compare(native, upstream):
    assert native["fixture"] == upstream["fixture"] and native["fixture"]
    names = [case["name"] for case in native["fixture"]]
    assert len(names) == len(set(names))
    assert set(names) == set(native["responses"]) == set(upstream["responses"])
    failures = []
    for case in native["fixture"]:
        name = case["name"]
        actual, expected = native["responses"][name], upstream["responses"][name]
        assert actual["status"] == expected["status"] == 200, (name, actual, expected)
        if "chunks" in expected:
            assert actual.get("done") and expected["done"], name
            assert actual.get("chunks") and expected["chunks"], name
        if stream_view(actual) != stream_view(expected):
            failures.append(name)
            print(json.dumps(dict(case=name, native=view(actual), upstream=view(expected))))
        if case.get("prefill_only"):
            for receipt in (actual, expected):
                rows = receipt.get("chunks", receipt.get("body"))
                if not isinstance(rows, list):
                    rows = [rows]
                for row in rows:
                    assert row["text"] == "" and row["output_ids"] == [], name
                    meta = row["meta_info"]
                    assert meta["completion_tokens"] == 0, name
                    assert meta["finish_reason"] == {"type": "length", "length": 0}, name
        if case.get("cache_hit"):
            for receipt in (actual, expected):
                rows = receipt.get("chunks", receipt.get("body"))
                if not isinstance(rows, list):
                    rows = [rows]
                finished = [row for row in rows if row["meta_info"]["finish_reason"]]
                assert finished and all(row["meta_info"]["cached_tokens"] > 0
                                        for row in finished), name
    assert not failures, f"AR7 HTTP mismatches: {failures}"
    print(f"{len(names)} exact prefill-only/parallel-sampling HTTP cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.record:
        fixture = json.loads(args.fixture.read_text())
        responses = {}
        for case in fixture:
            if case.get("flush", True):
                request = urllib.request.Request(args.record + "/flush_cache", data=b"{}",
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=180) as response:
                    assert response.status == 200
                    response.read()
            responses[case["name"]] = post(args.record, case["path"], case["body"])
        args.output.write_text(json.dumps(dict(fixture=fixture, responses=responses), indent=2) + "\n")
        return 0
    paths = [os.environ.get("QVAC_GRID_TEST_PREFILL_HTTP_" + side)
             for side in ("NATIVE", "UPSTREAM")]
    if not all(paths):
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_PREFILL_HTTP_NATIVE/UPSTREAM")
        return 77
    compare(*(json.loads(Path(path).read_text()) for path in paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
