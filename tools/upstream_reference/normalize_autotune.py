#!/usr/bin/env python3
"""Normalize SGLang autotuner results into one package data file.

Development/release tool. Inputs:

* FlashInfer's autotune cache (~/.cache/sglang/flashinfer/autotune/<ver>/<sm>/
  <hash>/rank_tp0_pp0_dp0.json): keys are Python reprs of
  (custom_op, runner, bucketed input shapes, extras); values are
  [runner, tactic], with a profiling signature in 0.7.2 and optional
  timing statistics as a fourth field in 0.7.4.
* Triton autotune results (<triton cache>/<id>/<kernel>.autotune.json);
  boolean key entries are recorded as 1 and 0.

Winners equal to the fallback tactic -1 are omitted (a miss selects the same).

Output JSON (also includes the cache's unchanged `_metadata` and its
SHA-256 in `_source.flashinfer_cache_sha256`):

  {"flashinfer": [{"op", "runner", "m_bucket", "n", "k", "tactic"}...],
   "flashinfer_trtllm_moe": [{"op", "m_bucket", "hidden_size",
       "intermediate_size", "num_experts", "num_local_experts", "top_k",
       "output_width", "tactic": [tile_N, config]}...],
   "triton": [{"kernel", "key", "config": {...}}...]}

A CuTe DSL tactic is a tuple, recorded as nested lists with its runner.

For FlashInfer GEMMs, the native runtime maps the runtime M with
map_to_hybrid_bucket_uncapped (flashinfer/fused_moe/utils.py) and uses the
matching tactic, or the fallback tactic -1 on a miss, as AutoTuner.choose_one
does outside tuning mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def parse_key(text: str):
    # Keys contain dtype names such as torch.float8_e4m3fn; quote the bare
    # ones. Some runners (CuteDSLMxfp8GemmRunner) already record them quoted.
    quoted = re.sub(r"(?<!['\w])torch\.(\w+)(?!['\w])", r"'torch.\1'", text)
    return eval(quoted, {"__builtins__": {}}, {})  # noqa: S307 - repr literal


def flashinfer_metadata(path: Path) -> dict:
    """The cache's environment stamp; a table without one cannot be placed."""
    metadata = json.loads(path.read_text()).get("_metadata")
    if not isinstance(metadata, dict) or not metadata.get("gpu"):
        raise SystemExit(f"{path} has no FlashInfer _metadata stamp with the GPU name")
    return metadata


def flashinfer_source(path: Path) -> dict:
    return {"flashinfer_cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def flashinfer_winner(op: str, value: object):
    """Discard measurement metadata, preserving the runner and tactic ABI."""
    if (not isinstance(value, list) or len(value) not in (2, 3, 4)
            or (len(value) >= 3 and not isinstance(value[2], list))
            or (len(value) == 4 and not isinstance(value[3], dict))):
        raise ValueError(f"invalid FlashInfer cache entry for {op}: {value!r}")
    return value[:2]


def flashinfer_rows(path: Path) -> list[dict]:
    rows = []
    for key, value in json.loads(path.read_text()).items():
        if key.startswith("_"):
            continue
        op, runner, shapes, extras = parse_key(key)
        runner_name, tactic = flashinfer_winner(op, value)
        if op in TRTLLM_MOE_OPS or op in ("trtllm::fused_moe::gemm1", "trtllm::fused_moe::gemm2"):
            continue  # trtllm_moe_rows
        if tactic == -1:
            continue  # the recorded winner is the fallback a miss also selects
        if op == "fp4_gemm":
            # (a[M, K/2], b[K/2, N], a_sf, b_sf, ...)
            m, k_packed = shapes[0]
            n = shapes[1][1]
            k = k_packed * 2
        elif op == "fp8_gemm":
            # (a[B, M, K], b[B, K, N], ...)
            _, m, k = shapes[0]
            n = shapes[1][2]
        elif op == "mxfp8_gemm":
            # (a[M, K], b[K, N], a_sf, b_sf, ...)
            m, k = shapes[0]
            n = shapes[1][1]
        elif op == "bf16_gemm":
            continue  # BF16 GEMMs follow the pin's split-K tables, not FlashInfer tactics
        elif op == "trtllm_batch_decode_mla":
            continue  # the TRT-LLM MLA decode kernels take no tactic
        else:
            raise SystemExit(f"unsupported autotuned op {op}")
        rows.append({"op": op, "runner": runner_name, "m_bucket": m, "n": n, "k": k,
                     "tactic": tactic, "extras": [str(e) for e in extras]})
    rows.sort(key=lambda r: (r["op"], r["n"], r["k"], r["m_bucket"]))
    return rows


def flashinfer_moe_rows(path: Path) -> list[dict]:
    """Keep MoERunner's full signature; strip only the dynamic row count.

    Scalars in extras retain their Python spelling, including dtype names.
    TP rank is intentionally absent in the cache key: TP ranks synchronize
    their timings before selecting one common winner.
    """
    rows = []
    for key, value in json.loads(path.read_text()).items():
        if key.startswith("_"):
            continue
        op, runner, shapes, extras = parse_key(key)
        if op not in ("trtllm::fused_moe::gemm1", "trtllm::fused_moe::gemm2"):
            continue
        runner_name, tactic = flashinfer_winner(op, value)
        if runner != "MoERunner" or runner_name != runner or len(shapes) != 5:
            raise ValueError(f"unsupported MoE cache signature: {key}")
        rows.append(dict(op=op, runner=runner, m_bucket=shapes[0][0],
                         shapes=[list(shapes[0][1:]), *map(list, shapes[1:])],
                         extras=list(map(str, extras)), tactic=tactic))
    return sorted(rows, key=lambda r: (str(r["shapes"]), str(r["extras"]), r["m_bucket"], r["op"]))


TRTLLM_MOE_OPS = ("flashinfer::trtllm_fp4_block_scale_moe", "flashinfer::trtllm_bf16_moe",
                  "flashinfer::trtllm_fp8_block_scale_moe")


def trtllm_moe_rows(path: Path) -> list[dict]:
    """TRT-LLM FP4/BF16 MoE winners keyed by op and the runner's fixed options.

    flashinfer/fused_moe/backends/trtllm/sm100_runner.py get_cache_key_extras:
    (op type, top_k, num_local_experts, num_experts, num_fused_shared_experts,
    dtype_act, dtype_weights, fp8_quantization_type, hidden_size,
    hidden_size_output, intermediate_size, activation_type, ...). The routed
    row count (shapes[0][0]) is the hybrid bucket; tactic is [tile_N, config].
    """
    rows = []
    for key, value in json.loads(path.read_text()).items():
        if key.startswith("_"):
            continue
        op, runner, shapes, extras = parse_key(key)
        if op not in TRTLLM_MOE_OPS:
            continue
        runner_name, tactic = flashinfer_winner(op, value)
        if runner != "MoERunner" or runner_name != runner:
            raise ValueError(f"unsupported TRT-LLM MoE cache signature: {key}")
        if tactic == -1:
            continue
        top_k, local, experts, shared = extras[1:5]
        hidden, hidden_out, intermediate, activation = extras[8:12]
        # Native serves SwiGLU (ActivationType 3) without fused shared experts.
        if shared or activation != 3 or hidden_out != hidden:
            raise ValueError(f"TRT-LLM MoE tuning outside the native method: {key}")
        if not (isinstance(tactic, list) and len(tactic) == 2):
            raise ValueError(f"TRT-LLM MoE tactic must be [tile_N, config]: {value!r}")
        # shapes[0] is MoeRunnerInputs.output: [rows, hidden] when finalized,
        # [rows, 0] for the do_finalize=False placeholder.
        rows.append(dict(op=op, m_bucket=shapes[0][0], hidden_size=hidden,
                         intermediate_size=intermediate, num_experts=experts,
                         num_local_experts=local, top_k=top_k,
                         output_width=shapes[0][1], tactic=tactic,
                         extras=list(map(str, extras))))
    return sorted(rows, key=lambda r: (r["op"], r["hidden_size"], r["intermediate_size"],
                                       r["num_experts"], r["top_k"], r["output_width"],
                                       r["m_bucket"]))


def triton_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        data = json.loads(path.read_text())
        timings = data["configs_timings"]
        best = min(timings, key=lambda entry: entry[1][0])[0]
        rows.append({"kernel": path.name.removesuffix(".autotune.json"),
                     # Boolean constexprs are key dimensions: the native table reads
                     # the key's leading numbers, so record them as 1 and 0.
                     "key": [int(value) if isinstance(value, bool) else value
                             for value in data["key"]],
                     "config": {**best["kwargs"], "num_warps": best["num_warps"],
                                "num_stages": best["num_stages"],
                                "num_ctas": best["num_ctas"]}})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flashinfer", type=Path, required=True)
    parser.add_argument("--triton", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--moe", action="store_true", help="normalize the full MoERunner signatures")
    args = parser.parse_args()
    data = ({"flashinfer_moe": flashinfer_moe_rows(args.flashinfer)} if args.moe else
            {"flashinfer": flashinfer_rows(args.flashinfer), "triton": triton_rows(args.triton)})
    if not args.moe and (moe := trtllm_moe_rows(args.flashinfer)):
        data["flashinfer_trtllm_moe"] = moe
    count = sum(len(v) for v in data.values())
    data = {"_metadata": flashinfer_metadata(args.flashinfer),
            "_source": flashinfer_source(args.flashinfer), **data}
    args.output.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{count} tuning entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
