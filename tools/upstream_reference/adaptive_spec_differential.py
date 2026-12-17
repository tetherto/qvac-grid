#!/usr/bin/env python3
"""Differential harness: SGLang's AdaptiveSpeculativeParams vs the C++ one.

Builds seeded random adaptive configs (candidate steps, EMA, warmup, interval,
hysteresis, EMA ceiling; plus DEFAULT_ADAPTIVE_CONFIG) and random event
sequences (route a batch size, feed verify acceptance, prune CUDA-graph batch
sizes per step), runs the reference AdaptiveSpeculativeParams on them and
writes

  <out>/cases_<seed>.txt      cases (input for qvac_grid_adaptive_spec_replay)
  <out>/upstream_<seed>.txt   the trace: chosen steps, switches, EMA (%.17g)

``qvac_grid_adaptive_spec_replay cases.txt`` prints the same trace for the
native module; the two files must be byte-identical.

Usage (CPU only, with the venv of the reference checkout):
  <venv>/bin/python tools/upstream_reference/adaptive_spec_differential.py \\
      --seeds 0-4 --cases 200 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
logging.disable(logging.CRITICAL)

from sglang.srt.speculative.adaptive_spec_params import (  # noqa: E402
    DEFAULT_ADAPTIVE_CONFIG,
    AdaptiveSpeculativeParams,
)


def g(x: float) -> str:
    return format(float(x), ".17g")


def make_config(rng: random.Random) -> dict:
    if rng.random() < 0.2:
        return DEFAULT_ADAPTIVE_CONFIG
    cfg: dict = {}
    for key, kind in (("ema_alpha", "f"), ("update_interval", "i"), ("warmup_batches", "i"),
                      ("down_hysteresis", "f"), ("up_hysteresis", "f"), ("ceiling_coeff", "f")):
        if rng.random() < 0.4:
            if kind == "i":
                cfg[key] = rng.randint(1 if key == "update_interval" else 0, 6)
            elif key == "ema_alpha":
                cfg[key] = round(rng.uniform(0.05, 0.9), 3)
            elif key == "ceiling_coeff":
                cfg[key] = rng.choice([0, 0.5, 1.0, 1.5, 2])
            else:
                cfg[key] = round(rng.uniform(-0.75, 0.75), 2)
    for bs in sorted(rng.sample([1, 2, 4, 8, 16, 32, 64], rng.randint(1, 4))):
        entry = {"candidate_steps": rng.sample(range(0, 9), rng.randint(1, 4))}
        for key in ("down_hysteresis", "up_hysteresis", "ceiling_coeff", "warmup_batches"):
            if rng.random() < 0.3:
                entry[key] = rng.randint(0, 3) if key == "warmup_batches" else round(rng.uniform(-0.5, 1.5), 2)
        cfg[str(bs)] = entry
    return cfg


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0-4")
    p.add_argument("--cases", type=int, default=200)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    first, _, last = a.seeds.partition("-")
    os.makedirs(a.out, exist_ok=True)
    for seed in range(int(first), int(last or first) + 1):
        rng = random.Random(seed)
        cases, trace = [], []
        for case in range(a.cases):
            cfg = make_config(rng)
            steps = sorted({s for k, e in cfg.items() if k.isdigit() for s in e["candidate_steps"]})
            initial = rng.choice(steps + [rng.randint(0, 9)])
            graph_bs = sorted(rng.sample(range(1, 80), rng.randint(1, 6))) if rng.random() < 0.6 else None
            params = AdaptiveSpeculativeParams(initial_steps=initial, cfg_path=None) if cfg is DEFAULT_ADAPTIVE_CONFIG else None
            if params is None:
                path = os.path.join(a.out, f"cfg_{seed}_{case}.json")
                with open(path, "w") as f:
                    json.dump(cfg, f)
                params = AdaptiveSpeculativeParams(initial_steps=initial, cfg_path=path)
                os.remove(path)
            params.set_cuda_graph_bs(graph_bs)
            lines = [f"case {case}", "config " + ("default" if cfg is DEFAULT_ADAPTIVE_CONFIG else json.dumps(cfg, separators=(",", ":"))), f"initial {initial}",
                     "graph_bs " + (",".join(map(str, graph_bs)) if graph_bs else "-")]
            out = [f"case {case} candidates {','.join(map(str, params.candidate_steps))}"]
            # Acceptance regime drifts, so slots climb and fall.
            mean = rng.uniform(0, 8)
            for _ in range(rng.randint(10, 120)):
                r = rng.random()
                bs = rng.choice([1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 100])
                if r < 0.05:
                    mean = rng.uniform(0, 8)
                if r < 0.25:
                    lines.append(f"route {bs}")
                    out.append(f"route {bs} {params.get_steps_for_batch(bs)}")
                elif r < 0.3:
                    step = rng.choice(params.candidate_steps + [9])
                    lines.append(f"graphbs {step}")
                    v = params.cuda_graph_bs_for_step(step)
                    out.append(f"graphbs {step} " + ("None" if v is None else ",".join(map(str, v))))
                else:
                    steps_now = params.get_steps_for_batch(bs)
                    n = rng.randint(0, 6)
                    acc = [max(0, min(steps_now, int(rng.gauss(mean, 1.5)))) for _ in range(n)]
                    lines.append(f"verify {bs} " + (",".join(map(str, acc)) if acc else "-"))
                    new = params.on_verify_complete(acc, batch_size=bs)
                    slot = params._route(bs)
                    out.append(f"verify {bs} {new} {slot.current_steps} {g(slot.ema_accept_len)}")
            lines.append("end")
            cases.extend(lines)
            trace.extend(out)
        with open(os.path.join(a.out, f"cases_{seed}.txt"), "w") as f:
            f.write("\n".join(cases) + "\n")
        with open(os.path.join(a.out, f"upstream_{seed}.txt"), "w") as f:
            f.write("\n".join(trace) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
