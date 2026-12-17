#!/usr/bin/env python3
"""Compare two drive_traffic.py recordings case by case.

Development/CI tool: run drive_traffic.py against SGLang and against
qvac_grid_server from fresh servers, then compare what a client observes:
output token ids, finish reasons, logprobs, cached tokens, chat messages
(content, reasoning, tool calls) and streamed chunks. Timing fields and ids
are ignored.
"""

import argparse
import json
import sys


def stream_chunks(lines):
    chunks = []
    for line in lines:
        for part in line.splitlines():
            part = part.strip()
            if part.startswith("data:") and part[5:].strip() != "[DONE]":
                chunks.append(json.loads(part[5:]))
    return chunks


def generate_view(result):
    meta = result.get("meta_info", {})
    return {
        "output_ids": result.get("output_ids"),
        "text": result.get("text"),
        "finish_reason": meta.get("finish_reason"),
        "cached_tokens": meta.get("cached_tokens"),
        "output_token_logprobs": meta.get("output_token_logprobs"),
        "input_token_logprobs": meta.get("input_token_logprobs"),
        "output_top_logprobs": meta.get("output_top_logprobs"),
    }


def openai_view(result):
    choices = []
    for choice in result.get("choices", []):
        message = choice.get("message") or {}
        calls = [(c["function"]["name"], c["function"]["arguments"])
                 for c in message.get("tool_calls") or []]
        choices.append({
            "text": choice.get("text"),
            "content": message.get("content"),
            "reasoning": message.get("reasoning_content"),
            "tool_calls": calls,
            "finish_reason": choice.get("finish_reason"),
            "logprobs": choice.get("logprobs"),
        })
    usage = result.get("usage") or {}
    return {"choices": choices, "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens")}


def view(result):
    if isinstance(result, list) and result and isinstance(result[0], str):
        chunks = stream_chunks(result)
        return {"chunks": len(chunks), "last": view(chunks[-1]) if chunks else None,
                "deltas": "".join(
                    (c.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                    for c in chunks)}
    if isinstance(result, list):
        return [view(item) for item in result]
    if isinstance(result, dict) and "choices" in result:
        return openai_view(result)
    if isinstance(result, dict):
        return generate_view(result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--allow", action="append", default=[], metavar="CASE",
                        help="case that may differ without failing (upstream is not "
                             "deterministic there); repeatable")
    args = parser.parse_args()
    reference = {c["name"]: c for c in json.load(open(args.reference))}
    candidate = {c["name"]: c for c in json.load(open(args.candidate))}
    same = 0
    failed = []
    for name, ref in reference.items():
        cand = candidate.get(name)
        if cand is None:
            print(f"{name:26} MISSING")
            failed.append(name)
            continue
        if not ref.get("ok") and not cand.get("ok") and ref.get("result") == cand.get("result"):
            # Both servers refused the request the same way.
            same += 1
            print(f"{name:26} same (refused)")
            continue
        if not cand.get("ok"):
            print(f"{name:26} ERROR {str(cand.get('result'))[:160]}")
            failed.append(name)
            continue
        a, b = view(ref["result"]), view(cand["result"])
        if a == b:
            same += 1
            print(f"{name:26} same")
            continue
        fields = sorted({k for k in (a if isinstance(a, dict) else {})
                         if isinstance(b, dict) and a.get(k) != b.get(k)})
        allowed = name in args.allow
        print(f"{name:26} DIFF {fields if fields else ''}{' (allowed)' if allowed else ''}")
        if not allowed:
            failed.append(name)
        if args.verbose:
            print("   upstream:", json.dumps(a)[:400])
            print("   native:  ", json.dumps(b)[:400])
    print(f"{same}/{len(reference)} identical")
    if failed:
        print("FAILED:", " ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
