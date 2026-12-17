#!/usr/bin/env python3
"""Shared Sampler differential against SGLang: penaltylib, SamplingBatchInfo
and Sampler.

  sampler_differential.py --replay <qvac_grid_sampler_replay> --manifest <manifest.json>
                          [--vocab V] [--skip-flashinfer] [--out DIR]

Run it with the reference checkout's Python on a GPU host. It builds random
sampling batches (penalties with a history of decode steps, logit_bias,
greedy and sampled rows, both sampling backends, seeded deterministic
sampling), computes the reference results with the reference's own
penalizer classes, apply_scaling_penalties and sampling functions, replays
the same cases through the native shared Sampler, and requires identical
results: processed logits (all-greedy cases), tokens and logprobs.

The reference calls those functions directly; the few lines of
Sampler.forward's standard path that glue them (temperature division,
softmax, log_softmax under deterministic inference, log(probs)) are copied
from the imported sampler module, since constructing its Sampler needs a
published server configuration. Unseeded cases start the reference's default
CUDA generator and the native Sampler's generator from the same seed, so
their draws must match too.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

import sglang.srt.layers.sampler as upstream_sampler
from sglang.srt.sampling.penaltylib import (
    BatchedFrequencyPenalizer,
    BatchedMinNewTokensPenalizer,
    BatchedPenalizerOrchestrator,
    BatchedPresencePenalizer,
    BatchedRepetitionPenalizer,
)
from sglang.srt.sampling.penaltylib.repetition_penalty import apply_scaling_penalties
from sglang.srt.sampling.sampling_params import TOP_K_ALL


class ScheduleBatchStub:
    """The ScheduleBatch fields the penalizers read (the orchestrator holds a
    weak reference to it)."""

    def __init__(self, reqs, device):
        self.reqs = reqs
        self.device = device


def row(**values) -> dict:
    base = dict(temperature=1.0, top_k=-1, top_p=1.0, min_p=0.0, frequency_penalty=0.0,
                presence_penalty=0.0, repetition_penalty=1.0, min_new_tokens=0,
                stop_token_ids=[], logit_bias=[], sampling_seed=42, position=0,
                return_logprobs=True)
    base.update(values)
    return base


def greedy(**values) -> dict:
    return row(top_k=1, **values)


def make_cases(rng: random.Random, vocab: int, skip_flashinfer: bool) -> list[dict]:
    hot = [rng.randrange(vocab) for _ in range(12)]

    def history(steps: int, batch: int) -> list[list[int]]:
        # Mostly a few hot tokens, so the frequency counts exceed one.
        return [[rng.choice(hot) if rng.random() < 0.7 else rng.randrange(vocab)
                 for _ in range(batch)] for _ in range(steps)]

    stops = [hot[0], hot[1], vocab - 1]
    penalty_rows = [
        dict(frequency_penalty=0.5),
        dict(presence_penalty=0.3),
        dict(repetition_penalty=1.17),
        dict(frequency_penalty=0.4, presence_penalty=0.25, repetition_penalty=1.1),
        dict(min_new_tokens=50, stop_token_ids=stops),
        dict(min_new_tokens=5, stop_token_ids=stops),
        dict(logit_bias=[[hot[2], 3.5], [hot[3], -2.0], [7, 1.25]]),
        dict(repetition_penalty=0.87, frequency_penalty=-0.3),
        dict(),
    ]
    cases = [
        dict(name="penalties_greedy", backend="flashinfer", deterministic=False,
             generator_seed=1, rows=[greedy(**r) for r in penalty_rows],
             history=history(24, len(penalty_rows))),
    ]
    seeds = [0, 42, 7, 2**40 + 3, 123456789, 99, 2**31 - 1, 5]

    def seeded_rows(extra: list[dict]) -> list[dict]:
        return [row(sampling_seed=seeds[i % len(seeds)], position=rng.randrange(1, 200000),
                    **values) for i, values in enumerate(extra)]

    simple = [dict(temperature=t) for t in (0.7, 1.0, 1.3, 0.5, 2.0, 0.9)]
    filtered = [dict(temperature=0.8, top_k=20), dict(temperature=1.0, top_p=0.9),
                dict(temperature=0.6, top_k=50, top_p=0.95), dict(temperature=1.1),
                dict(top_k=1), dict(temperature=0.7, top_k=5, top_p=0.5)]
    penalized = [dict(temperature=0.8, top_k=40, frequency_penalty=0.5, presence_penalty=0.2),
                 dict(temperature=1.0, repetition_penalty=1.2, logit_bias=[[hot[4], 2.0]]),
                 dict(top_k=1, frequency_penalty=0.3), dict(temperature=0.9, top_p=0.85)]
    cases += [
        dict(name="deterministic_greedy", backend="pytorch", deterministic=True,
             generator_seed=1, rows=[greedy(**r) for r in penalty_rows],
             history=history(24, len(penalty_rows))),
        dict(name="seeded_simple", backend="pytorch", deterministic=True, generator_seed=2,
             rows=seeded_rows(simple), history=[]),
        dict(name="seeded_top_k_top_p", backend="pytorch", deterministic=True, generator_seed=3,
             rows=seeded_rows(filtered), history=[]),
        dict(name="seeded_penalties", backend="pytorch", deterministic=True, generator_seed=4,
             rows=seeded_rows(penalized), history=history(16, len(penalized))),
        dict(name="pytorch_unseeded", backend="pytorch", deterministic=False,
             generator_seed=1234,
             rows=[row(**r) for r in filtered] + [row(temperature=0.9, min_p=0.05),
                                                    row(temperature=1.2, top_k=30, min_p=0.1)],
             history=[]),
        dict(name="gumbel_unseeded", backend="flashinfer", deterministic=False,
             generator_seed=77, rows=[row(**r) for r in simple], history=[]),
    ]
    for deterministic in (False, True):
        for bounds in ([1, 5, 20, 50], [vocab, 7], [TOP_K_ALL, 7]):
            cases.append(dict(name=f"topk_bound_{deterministic}_{bounds[0]}",
                backend="pytorch", deterministic=deterministic, generator_seed=1234,
                rows=seeded_rows([dict(top_k=k, top_p=0.9) for k in bounds]), history=[]))
    if not skip_flashinfer:
        cases += [
            dict(name="flashinfer_top_k_top_p", backend="flashinfer", deterministic=False,
                 generator_seed=4321, rows=[row(**r) for r in filtered], history=[]),
            dict(name="flashinfer_min_p", backend="flashinfer", deterministic=False,
                 generator_seed=8765,
                 rows=[row(**r) for r in filtered] + [row(temperature=0.9, min_p=0.05)],
                 history=[]),
        ]
    return cases


def upstream_case(case: dict, logits: torch.Tensor, vocab: int) -> dict:
    """Reference penalties, logit_bias and Sampler.forward for one batch."""
    device = logits.device
    rows = case["rows"]
    batch = len(rows)
    # BatchedPenalizerOrchestrator over a batch of requests (only the fields
    # the penalizers read).
    reqs = [SimpleNamespace(
        sampling_params=SimpleNamespace(
            frequency_penalty=r["frequency_penalty"], presence_penalty=r["presence_penalty"],
            repetition_penalty=r["repetition_penalty"], min_new_tokens=r["min_new_tokens"],
            stop_token_ids=set(r["stop_token_ids"])),
        eos_token_ids=None,
        tokenizer=SimpleNamespace(additional_stop_token_ids=None, eos_token_id=None))
        for r in rows]
    schedule_batch = ScheduleBatchStub(reqs, device)
    orchestrator = BatchedPenalizerOrchestrator(
        vocab_size=vocab, batch=schedule_batch,
        penalizers={BatchedFrequencyPenalizer, BatchedMinNewTokensPenalizer,
                    BatchedPresencePenalizer, BatchedRepetitionPenalizer})
    if orchestrator.is_required:
        for step in case["history"]:
            orchestrator.cumulate_output_tokens(
                torch.tensor(step, dtype=torch.int64, device=device))
        # SamplingBatchInfo.update_penalties, then
        # _apply_pre_grammar_logits_transforms.
        additive = torch.zeros((batch, vocab), dtype=torch.float32, device=device)
        orchestrator.accumulate_additive_penalties(additive)
        scaling = orchestrator.accumulate_scaling_penalties()
        logits.add_(additive)
        if scaling is not None:
            apply_scaling_penalties(logits, scaling)
    if any(r["logit_bias"] for r in rows):
        logit_bias = torch.zeros(batch, vocab, device=device)
        for i, r in enumerate(rows):
            for token, value in r["logit_bias"]:
                logit_bias[i, int(token)] = value
        logits.add_(logit_bias)

    greedy_rows = [r["top_k"] == 1 for r in rows]
    if all(greedy_rows):
        ids = upstream_sampler.sampler_argmax(logits)
        logprobs = torch.nn.functional.log_softmax(logits, dim=-1)
    else:
        deterministic = case["deterministic"]
        temperatures = torch.tensor([1.0 if g else r["temperature"]
                                     for g, r in zip(greedy_rows, rows)],
                                    dtype=torch.float, device=device).view(-1, 1)
        top_k_values = [1 if g else (TOP_K_ALL if r["top_k"] == -1 else r["top_k"])
                        for g, r in zip(greedy_rows, rows)]
        top_ks = torch.tensor(top_k_values, dtype=torch.int32, device=device)
        top_ps = torch.tensor([r["top_p"] for r in rows], dtype=torch.float, device=device)
        min_ps = torch.tensor([r["min_p"] for r in rows], dtype=torch.float, device=device)
        need_top_k = any(k != TOP_K_ALL for k in top_k_values)
        need_top_p = any(r["top_p"] != 1.0 for r in rows)
        need_min_p = any(r["min_p"] > 0 for r in rows)
        seeds = (torch.tensor([r["sampling_seed"] for r in rows], dtype=torch.int64,
                              device=device) if deterministic else None)
        positions = torch.tensor([r["position"] for r in rows], dtype=torch.int64,
                                 device=device)
        # Sampler.forward, standard path.
        logits.div_(temperatures)
        logprobs = (torch.nn.functional.log_softmax(logits, dim=-1) if deterministic
                    else None)
        logits[:] = torch.softmax(logits, dim=-1)
        probs = logits
        if not (need_top_k or need_top_p or need_min_p):
            ids = upstream_sampler.sampling_from_probs_torch(probs, sampling_seed=seeds,
                                                             positions=positions)
        elif case["backend"] == "flashinfer":
            if need_min_p:
                # sampling_renorm.renorm_deterministic(): deterministic
                # renorm when TP > 1 or under deterministic inference.
                deterministic_renorm = case.get("tp_size", 1) > 1 or deterministic
                probs = upstream_sampler.top_p_renorm_prob(
                    probs, top_ps, deterministic=deterministic_renorm)
                probs = upstream_sampler.top_k_renorm_prob(
                    probs, top_ks, deterministic=deterministic_renorm)
                ids = upstream_sampler.min_p_sampling_from_probs(probs, min_ps)
            else:
                ids = upstream_sampler.top_k_top_p_sampling_from_probs(
                    probs.contiguous(), top_ks, top_ps, filter_apply_order="joint")
        else:
            ids = upstream_sampler.top_k_top_p_min_p_sampling_from_probs_torch(
                probs, top_ks, top_ps, min_ps, need_min_p, seeds, positions,
                max_top_k=max(top_k_values) if all(1 <= k < TOP_K_ALL for k in top_k_values) else None)
        if logprobs is None:
            logprobs = torch.log(logits)
    chosen = logprobs.clamp(min=torch.finfo(torch.float32).min).gather(
        1, ids.long().view(-1, 1)).view(-1)
    return {"tokens": ids.long().tolist(), "logprobs": chosen.tolist(),
            "all_greedy": all(greedy_rows)}


def f32(value: float) -> bytes:
    return struct.pack("<f", value)


def main() -> int:
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--skip-flashinfer", action="store_true",
                        help="leave out cases needing the package's FlashInfer sampling module")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: no CUDA device")
        return 0

    out = args.out or Path(tempfile.mkdtemp(prefix="sampler-differential-"))
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    cases = make_cases(rng, args.vocab, args.skip_flashinfer)
    # Repeated FlashInfer draws after Torch RNG consumption, and the TP2
    # deterministic renorm policy.
    for case in list(cases):
        if case["name"].startswith("flashinfer_"):
            case["draws"] = 4
            case["uniform_numels"] = 13
            extra = copy.deepcopy(case)
            extra["name"] += "_tp2"
            extra["tp_size"] = 2
            cases.append(extra)
    expected = {}
    for case in cases:
        generator = torch.Generator().manual_seed(rng.randrange(2**31))
        scale = 4.0 + 4.0 * torch.rand(len(case["rows"]), 1, generator=generator)
        logits = torch.randn(len(case["rows"]), args.vocab, generator=generator) * scale
        case["logits"] = f"{case['name']}.f32"
        (out / case["logits"]).write_bytes(logits.numpy().tobytes())
        torch.manual_seed(case["generator_seed"])
        torch.cuda.manual_seed(case["generator_seed"])
        device_logits = logits.cuda()
        if case.get("uniform_numels"):
            torch.rand(case["uniform_numels"], device=device_logits.device)
        with set_batch_invariant_mode(case["deterministic"]):
            expected[case["name"]] = upstream_case(case, device_logits, args.vocab)
            for _ in range(1, case.get("draws", 1)):
                result = upstream_case(case, logits.cuda(), args.vocab)
                for field in ("tokens", "logprobs"):
                    expected[case["name"]][field].extend(result[field])
        if expected[case["name"]]["all_greedy"]:
            (out / f"{case['name']}.upstream").write_bytes(
                device_logits.cpu().numpy().tobytes())
    (out / "cases.json").write_text(json.dumps({"vocab": args.vocab, "cases": cases}))

    native_dir = out / "native"
    subprocess.run([str(args.replay), str(args.manifest), str(out / "cases.json"),
                    str(native_dir)], check=True)
    native = json.loads((native_dir / "results.json").read_text())

    failures = 0
    for case in cases:
        name = case["name"]
        want, got = expected[name], native[name]
        problems = []
        if want["tokens"] != got["tokens"]:
            rows = [i for i, (a, b) in enumerate(zip(want["tokens"], got["tokens"])) if a != b]
            problems.append(f"tokens differ in rows {rows}")
        else:
            rows = [i for i, (a, b) in enumerate(zip(want["logprobs"], got["logprobs"]))
                    if b is None or f32(a) != f32(b)]
            if rows:
                problems.append(f"logprobs differ in rows {rows}")
        if want["all_greedy"]:
            upstream_logits = (out / f"{name}.upstream").read_bytes()
            native_logits = (native_dir / f"{name}.logits").read_bytes()
            if upstream_logits != native_logits:
                a = torch.frombuffer(bytearray(upstream_logits), dtype=torch.float32)
                b = torch.frombuffer(bytearray(native_logits), dtype=torch.float32)
                problems.append(f"processed logits differ in {(a != b).sum().item()} values, "
                                f"max |diff| {(a - b).abs().max().item():.3g}")
        print(f"{'FAIL' if problems else 'ok  '} {name:24} {'; '.join(problems)}", flush=True)
        failures += bool(problems)
    print(f"{len(cases) - failures}/{len(cases)} cases identical to upstream ({out})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
