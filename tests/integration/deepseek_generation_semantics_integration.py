#!/usr/bin/env python3
"""Exercise DeepSeek stopping, sampling controls, and logprobs over HTTP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import urllib.error
import urllib.request


def post(url, payload):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def generate(base, **sampling):
    return post(
        base + "/generate",
        {"input_ids": [9419] * 128, "sampling_params": sampling},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--constraint", action="store_true")
    parser.add_argument("--speculative", action="store_true",
                        help="check pinned-upstream DSpark's relaxed penalty semantics")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    ignored = generate(base, temperature=0, max_new_tokens=4,
                       ignore_eos=True, stop_token_ids=[9419])
    assert len(ignored["output_ids"]) == 4, ignored
    stopped = generate(base, temperature=0, max_new_tokens=4,
                       ignore_eos=False, stop_token_ids=[9419])
    # The matched stop token is dropped from the text only; output_ids keep
    # it and usage counts it.
    assert stopped["output_ids"] == [9419] and stopped["text"] == "" and \
        stopped["meta_info"]["completion_tokens"] == 1, stopped
    minimum = generate(base, temperature=0, max_new_tokens=4,
                       min_new_tokens=3, stop_token_ids=[9419])
    if args.speculative:
        # DSpark can emit a stop token before min_new_tokens: the control
        # applies to ordinary target decoding only.
        assert minimum["output_ids"][0] != 9419, minimum
    else:
        assert len(minimum["output_ids"]) >= 3, minimum
    # Regression: a short greedy request that ran at least one speculative
    # round (the generates above) must not poison later long requests. The
    # CUDA-graph runner once captured the warm-up's FlashMLA split plan and
    # replayed it for every later sequence length, truncating attention.
    long_prompt = "\n\n".join(
        f"Section {index}. The committee reviewed item {index * 7 % 101} and "
        f"recorded {index * 13 % 977} observations about the {index % 5} "
        "phase of the project, noting that the schedule, the budget and the "
        "risk register were all updated before the next review."
        for index in range(1, 260)) + "\n\nSummarize the sections above."
    long_graph = post(base + "/generate", {
        "text": long_prompt,
        # This is a graph-integrity probe, not an EOS-quality assertion. The
        # model can legitimately finish a concise summary early, so force the
        # long decode that is needed to expose a stale captured split plan.
        "sampling_params": {"temperature": 0, "max_new_tokens": 256,
                            "ignore_eos": True}})
    assert long_graph["meta_info"]["prompt_tokens"] >= 4000, long_graph["meta_info"]
    # The graph and eager greedy paths legitimately diverge after a few
    # tokens on a long prompt, so the check is on the symptom: a poisoned
    # server emitted short, garbled DSML fragments.
    assert len(long_graph["output_ids"]) >= 200, long_graph["text"][:200]
    assert "<｜DSML｜" not in long_graph["text"], long_graph["text"][:200]
    tool = {"type": "function", "function": {
        "name": "add", "description": "Add two integers",
        "parameters": {"type": "object", "properties": {
            "a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"]}}}
    for temperature in ((0, 0.8) if args.speculative else (0,)):
        long_chat = post(base + "/v1/chat/completions", {
            "model": "DeepSeek-V4-Flash-0731",
            "messages": [{"role": "user", "content":
                          long_prompt + " Then use add to compute 2+3."}],
            "tools": [tool], "max_tokens": 512, "temperature": temperature})
        message = long_chat["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        assert calls and calls[0]["function"]["name"] == "add", long_chat
        arguments = json.loads(calls[0]["function"]["arguments"])
        assert set(arguments) == {"a", "b"}, long_chat
        assert "<｜DSML｜" not in (message.get("content") or ""), long_chat

    biased = generate(base, temperature=0, max_new_tokens=2,
                      ignore_eos=True, logit_bias={"9419": -100})
    assert biased["output_ids"][0] != 9419, biased
    for name in ("repetition_penalty", "presence_penalty", "frequency_penalty"):
        penalized = generate(base, temperature=0, max_new_tokens=3,
                             ignore_eos=True, **{name: 2.0})["output_ids"]
        if args.speculative or name != "repetition_penalty":
            # DSpark verification keeps repeating the prompt token under every
            # penalty; the target-only path does too for presence/frequency
            # 2.0 (the greedy margin exceeds the additive penalty) and only
            # repetition_penalty 2.0 flips the second token.
            assert penalized == [9419] * 3, (name, penalized)
        else:
            assert penalized[0] == 9419 and penalized[1] != 9419, (name, penalized)

    # min_p is refused under any speculative algorithm (HTTP 400).
    min_p = {} if args.speculative else dict(min_p=0.1)
    sampled_args = dict(temperature=0.8, top_k=20, top_p=0.8, **min_p,
                        max_new_tokens=4, ignore_eos=True)
    sampled_a = generate(base, **sampled_args)["output_ids"]
    sampled_b = generate(base, **sampled_args)["output_ids"]
    # Seed-repeatability is guaranteed only in the explicit
    # deterministic-inference server mode. The default mode ignores the seed.
    assert len(sampled_a) == len(sampled_b) == 4
    min_p_args = dict(temperature=0.8, top_k=20, top_p=0.8, min_p=0.2,
                      max_new_tokens=16, ignore_eos=True)
    if args.speculative:
        try:
            refused = generate(base, **min_p_args)
        except urllib.error.HTTPError as error:
            assert error.code == 400, error
        else:
            raise AssertionError(f"min_p was accepted with speculative decoding: {refused}")
    else:
        min_p_sampled = generate(base, **min_p_args)["output_ids"]
        assert len(min_p_sampled) == 16, min_p_sampled

    completion = post(base + "/v1/completions", {
        "model": "DeepSeek-V4-Flash-0731", "prompt": [9419] * 128,
        "max_tokens": 4, "temperature": 0, "logprobs": 3,
    })
    logprobs = completion["choices"][0]["logprobs"]
    assert len(logprobs["token_logprobs"]) == 4, completion
    assert len(logprobs["top_logprobs"]) == 4, completion
    assert all(len(row) > 0 for row in logprobs["top_logprobs"]), completion

    if args.constraint:
        constrained = post(base + "/v1/completions", {
            "model": "DeepSeek-V4-Flash-0731", "prompt": "Reply with yes.",
            "max_tokens": 8, "temperature": 0, "regex": "(yes|no)",
        })
        assert constrained["choices"][0]["text"].strip() in ("yes", "no"), constrained
        # A one-token regex may finish in prefill and never enter DSpark.
        # This chain requires several verification/commit rounds, including
        # matcher rollback for draft tokens that do not match the regex.
        for temperature in (0, 0.8):
            chain = post(base + "/v1/completions", {
                "model": "DeepSeek-V4-Flash-0731", "prompt": "Continue:",
                "max_tokens": 24, "temperature": temperature,
                "regex": "(yes ){8}yes",
            })
            assert chain["choices"][0]["text"] == "yes yes yes yes yes yes yes yes yes", chain
            assert chain["usage"]["completion_tokens"] > 5, chain
        def run_constrained(text):
            return post(base + "/v1/completions", {
                "model": "DeepSeek-V4-Flash-0731", "prompt": "Continue:",
                "max_tokens": 24, "temperature": 0,
                "regex": f"({text} ){{8}}{text}",
            })["choices"][0]["text"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            yes, no = list(pool.map(run_constrained, ("yes", "no")))
        assert yes == "yes yes yes yes yes yes yes yes yes", yes
        assert no == "no no no no no no no no no", no

        # Structural-tag auto tool calls may have an empty valid suffix before
        # EOS. XGrammar's IsCompleted() is therefore not a request terminal;
        # speculative grammar walking must stop only after IsTerminated().
        tool = {"type": "function", "function": {
            "name": "add", "description": "Add two integers", "strict": True,
            "parameters": {"type": "object", "properties": {
                "a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"]}}}
        for choice in ("auto", "required"):
            response = post(base + "/v1/chat/completions", {
                "model": "DeepSeek-V4-Flash-0731",
                "messages": [{"role": "user", "content": "Use add to compute 2+3."}],
                "tools": [tool], "tool_choice": choice,
                "max_tokens": 160, "temperature": 1,
            })
            calls = response["choices"][0]["message"].get("tool_calls") or []
            if choice == "required":
                assert calls and calls[0]["function"]["name"] == "add", response
                assert json.loads(calls[0]["function"]["arguments"]) == {
                    "a": 2, "b": 3}, response
            assert len(generate(base, temperature=0, max_new_tokens=1)
                       ["output_ids"]) == 1

    print(json.dumps({"passed": True, "sampled_ids": sampled_a,
                      "logprob_count": len(logprobs["token_logprobs"]),
                      "constraint_tested": args.constraint}))


if __name__ == "__main__":
    main()
