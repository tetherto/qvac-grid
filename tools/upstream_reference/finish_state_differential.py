#!/usr/bin/env python3
"""Differential harness: SGLang's Req.update_finish_state vs qvac_grid::update_finish_state.

Builds seeded random requests and runs the reference
``Req.update_finish_state`` step by step. Each
request has stop token ids, EOS ids, ignore_eos, stop strings, a length
budget, an optional grammar that terminates at some output length, and a
token chain accepted 1-4 tokens per step (speculative decoding accepts
several). A table tokenizer decodes each id to a fixed short string, so stop
strings can span token boundaries; ids past the vocabulary exercise the
out-of-range check. Writes

  <out>/cases_<seed>.txt      the requests (input for the C++ replay)
  <out>/upstream_<seed>.txt   one line per step: finished?, reason, finished_len

``qvac_grid_finish_state_replay cases.txt`` prints the same lines for the
native module, so the two files must be byte-identical. min_new_tokens is 0:
native gates stop tokens on it where the reference masks them in the sampler.

Usage (CPU only, with the venv of the reference checkout):
  <sglang-venv>/bin/python \\
      tools/upstream_reference/finish_state_differential.py --seeds 0-4 --out ~/temp/finish_diff
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from sglang.srt.managers.schedule_batch import (  # noqa: E402
    FINISH_LENGTH,
    FINISH_MATCHED_STR,
    FINISH_MATCHED_TOKEN,
    Req,
)

VOCAB = 24
OUT_OF_RANGE = 40
ALPHABET = "ab<>/s"


def table(rng: random.Random) -> list[str]:
    return ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 3)))
            for _ in range(VOCAB)]


def make_case(rng: random.Random, strings: list[str]) -> dict:
    max_new = rng.randint(1, 12)
    oov = rng.random() < 0.1
    stop_ids = rng.sample(range(VOCAB), rng.randint(0, 1 if oov else 3))
    eos_ids = rng.sample(range(VOCAB), rng.randint(0, 1 if oov else 2))
    chain = [rng.randrange(VOCAB) for _ in range(max_new + 3)]
    if oov:
        chain[rng.randrange(len(chain))] = OUT_OF_RANGE
    stop_strs = []
    for _ in range(rng.randint(0, 2)):
        text = "".join(strings[t] for t in chain if t < VOCAB)
        start = rng.randrange(len(text))
        stop_strs.append(text[start:start + rng.randint(1, 4)])
    steps, total = [], 0
    while total < len(chain):
        n = min(rng.randint(1, 4), len(chain) - total)
        steps.append(n)
        total += n
    return {
        "max_new": max_new,
        "ignore_eos": int(rng.random() < 0.15),
        "stop_ids": stop_ids,
        "eos_ids": eos_ids,
        "stop_strs": stop_strs,
        "grammar_at": rng.randint(1, len(chain)) if rng.random() < 0.2 else 0,
        "chain": chain,
        "steps": steps,
    }


def reason_text(req: Req) -> str:
    reason = req.finished_reason
    if isinstance(reason, FINISH_MATCHED_TOKEN):
        return f"matched_token {reason.matched}"
    if isinstance(reason, FINISH_MATCHED_STR):
        return f"matched_str {reason.matched}"
    if isinstance(reason, FINISH_LENGTH):
        return f"length {reason.length}"
    raise TypeError(f"unexpected finish reason {reason!r}")


def run_case(index: int, case: dict, strings: list[str]) -> list[str]:
    req = Req.__new__(Req)
    req.rid = f"case{index}"
    req.output_ids = []
    req.finished_reason = None
    req.finished_len = None
    req.to_finish = None
    req.decoded_text = ""
    req.vocab_size = VOCAB
    req.eos_token_ids = set(case["eos_ids"])
    req.tokenizer = SimpleNamespace(
        decode=lambda ids: "".join(strings[t] for t in ids),
        eos_token_id=None, additional_stop_token_ids=None)
    req.sampling_params = SimpleNamespace(
        ignore_eos=bool(case["ignore_eos"]), stop_token_ids=set(case["stop_ids"]),
        stop_strs=list(case["stop_strs"]), stop_regex_strs=[],
        stop_str_max_len=max((len(s) for s in case["stop_strs"]), default=0),
        stop_regex_max_len=0, max_new_tokens=case["max_new"])
    grammar_at = case["grammar_at"]
    req.grammar = (SimpleNamespace(is_terminated=lambda: len(req.output_ids) >= grammar_at)
                   if grammar_at else None)
    lines, consumed = [], 0
    for step, n in enumerate(case["steps"]):
        req.output_ids.extend(case["chain"][consumed:consumed + n])
        consumed += n
        req.update_finish_state(new_accepted_len=n)
        if not req.finished():
            lines.append(f"case={index} step={step} running")
            continue
        finished_len = len(req.output_ids) if req.finished_len is None else req.finished_len
        replaced = ",".join(str(t) for t in req.output_ids)
        lines.append(f"case={index} step={step} {reason_text(req)} "
                     f"finished_len={finished_len} output={replaced}")
        break
    return lines


def write_case(f, case: dict) -> None:
    def ints(values):
        return ",".join(str(v) for v in values) or "-"
    f.write(f"case max_new={case['max_new']} ignore_eos={case['ignore_eos']} "
            f"grammar_at={case['grammar_at']} stop_ids={ints(case['stop_ids'])} "
            f"eos_ids={ints(case['eos_ids'])} chain={ints(case['chain'])} "
            f"steps={ints(case['steps'])} stop_strs={'|'.join(case['stop_strs']) or '-'}\n")


def seeds(text: str) -> range:
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--cases", type=int, default=400)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for seed in seeds(args.seeds):
        rng = random.Random(seed)
        strings = table(rng)
        cases = [make_case(rng, strings) for _ in range(args.cases)]
        with open(os.path.join(args.out, f"cases_{seed}.txt"), "w") as f:
            f.write(f"table {VOCAB} " + " ".join(strings) + "\n")
            for case in cases:
                write_case(f, case)
        with open(os.path.join(args.out, f"upstream_{seed}.txt"), "w") as f:
            for index, case in enumerate(cases):
                for line in run_case(index, case, strings):
                    f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
