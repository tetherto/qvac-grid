#!/usr/bin/env python3
"""Humming MXFP4 MoE reference for the native layer test.

  humming_moe_fixture.py <out.safetensors> [--device N] [--hidden H]
      [--intermediate I] [--experts E] [--top-k K] [--swiglu-limit L]
      [--routed-scaling-factor S] [--tokens 1,5,...] [--repeats R]

Builds one routed-expert layer with random MXFP4 weights (E8M0 group-32
scales) in the checkpoint layout DeepSeek V4/V4.1 loads, prepares it with
SGLang's own prepare_humming_moe_layer ({"quant_method": "mxfp4"}, the
Mxfp4HummingMoEMethod path) and runs the HummingRunnerCore indexed GEMM
(fused_experts_none_to_humming) for each token count, with random routing and
the routed scaling factor applied by moe_fused_mul_sum. Saves the logical
inputs (w13, w2, s13, s2), each case's hidden states, top-k weights and ids,
and the output. The defaults are DeepSeek V4.1 Flash's routed experts at TP8.

Each case runs --repeats times. Humming's stream-K GEMMs reduce a tile split
into more than three slices with unordered BF16 atomics, so the reference
itself is not bitwise reproducible for some token counts. The fixture records
that spread: `out` is the first run, `lo`/`hi` the elementwise extremes over
all runs, `differing_runs` how many runs differ from the first and
`differing_elements` the most elements one run changed against the first.
Where the reference reproduces itself the native layer must match it bitwise;
elsewhere it must stay within the reference range widened by twice its
largest spread, changing at most twice as many elements as one reference run
does.

The reference layer pads N and K to 256 and 128; the native layer pads to the
multiples in kernels/specs/humming_kernels.json. Zero padding does not change
the product, but the release's heuristics pick tiles from the padded shape, so
the fixture prepares the reference layer with the spec's multiples (--spec) to
compare the same kernels. For the same reason the reference runner gets the
spec's measured tuning intervals (tuning_overrides), cut into the release's
table exactly as the sidecar cuts them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

import sglang.srt.layers.moe.moe_runner.humming as humming_runner
import sglang.srt.layers.quantization.humming_utils as humming_utils
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.humming import (
    HummingGemmType,
    HummingRunnerCore,
    HummingRunnerInput,
)
from sglang.srt.layers.quantization.humming_utils import prepare_humming_moe_layer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "aot"))
import kernel_specs  # noqa: E402  (tools/aot: the spec directory the sidecar reads)

SPEC = kernel_specs.directory() / "humming_kernels.json"


def use_spec(spec: dict) -> None:
    """The reference layer with the spec's N/K multiples instead of 256/128, and
    its runner's tuning tables with the spec's measured intervals cut in exactly
    as the sidecar cuts them (tools/aot/humming_kernels.py)."""
    import humming_kernels
    from humming.config import GemmType
    from humming.device import current_device

    base = humming_utils.HummingMethod
    pad_n, pad_k = int(spec["pad_n_to_multiple"]), int(spec["pad_k_to_multiple"])

    def prepare_layer_meta(**kwargs):
        kwargs.update(pad_n_to_multiple=pad_n, pad_k_to_multiple=pad_k)
        return base.prepare_layer_meta(**kwargs)

    def get_default_tuning_configs(layer, use_f16_accum=False, use_batch_invariant=False,
                                   use_m_major_input_scale=False, gemm_type=GemmType.DENSE,
                                   sublayer_name=""):
        table = base.get_default_tuning_configs(
            layer=layer, use_f16_accum=use_f16_accum, use_batch_invariant=use_batch_invariant,
            use_m_major_input_scale=use_m_major_input_scale, gemm_type=gemm_type,
            sublayer_name=sublayer_name)
        meta = base._get_meta(layer, sublayer_name)
        gemm = GemmType(gemm_type)
        problem = dict(sm_version=int(meta.sm_version), num_sms=int(current_device.sm_count),
                       num_experts=int(meta.num_experts), shape_n=int(meta.shape_n),
                       shape_k=int(meta.shape_k), a_dtype=str(meta.a_dtype),
                       b_dtype=str(meta.b_dtype), gemm_type=gemm.value)
        return humming_kernels.splice_tuning([list(entry) for entry in table],
                                             humming_kernels.tuning_overrides(spec, problem),
                                             gemm == GemmType.INDEXED, use_f16_accum)

    method = type(base.__name__, (base,), {
        "prepare_layer_meta": staticmethod(prepare_layer_meta),
        "get_default_tuning_configs": staticmethod(get_default_tuning_configs)})
    humming_utils.HummingMethod = method
    humming_runner.HummingMethod = method


class Experts(torch.nn.Module):
    """The FusedMoE attributes prepare_humming_moe_layer and the runner read."""

    def __init__(self, w13, w2, s13, s2, hidden, intermediate, experts):
        super().__init__()
        self.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        self.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(s13, requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(s2, requires_grad=False)
        self.hidden_size = hidden
        self.intermediate_size_per_partition = intermediate
        self.num_local_experts = experts
        self.params_dtype = torch.bfloat16
        self.with_bias = False
        self.layer_name = "model.layers.0.mlp.experts"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate", type=int, default=288)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--swiglu-limit", type=float, default=10.0)
    parser.add_argument("--routed-scaling-factor", type=float, default=1.5)
    parser.add_argument("--tokens", default="1,5,64,320,2048")
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--spec", default=str(SPEC),
                        help="humming_kernels.json whose pad_n/k_to_multiple the native layer uses")
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    use_spec(spec)
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    g = torch.Generator(device=device).manual_seed(20261127)
    hidden, inter, experts, top_k = args.hidden, args.intermediate, args.experts, args.top_k

    def fp4(rows, columns):
        return torch.randint(0, 256, (experts, rows, columns // 2), dtype=torch.uint8,
                             device=device, generator=g)

    def e8m0(rows, columns):
        # 2^-6 .. 2^-3: finite products for unit-scale activations.
        return torch.randint(121, 125, (experts, rows, (columns + 31) // 32), dtype=torch.uint8,
                             device=device, generator=g).view(torch.float8_e8m0fnu)

    w13, s13 = fp4(2 * inter, hidden), e8m0(2 * inter, hidden)
    w2, s2 = fp4(hidden, inter), e8m0(hidden, inter)
    tensors = {"w13": w13.cpu(), "w2": w2.cpu(), "s13": s13.view(torch.uint8).cpu(),
               "s2": s2.view(torch.uint8).cpu()}
    layer = Experts(w13.clone(), w2.clone(), s13.clone(), s2.clone(), hidden, inter, experts)
    prepare_humming_moe_layer(layer, {"quant_method": "mxfp4"})
    config = MoeRunnerConfig(num_experts=experts, num_local_experts=experts, hidden_size=hidden,
                             intermediate_size_per_partition=inter, top_k=top_k,
                             params_dtype=torch.bfloat16, activation="silu",
                             swiglu_limit=args.swiglu_limit,
                             routed_scaling_factor=args.routed_scaling_factor)
    runner = HummingRunnerCore(config)
    runner.layer = layer
    for index, m in enumerate(int(x) for x in args.tokens.split(",")):
        x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device, generator=g)
        ids = torch.stack([torch.randperm(experts, device=device, generator=g)[:top_k]
                           for _ in range(m)]).to(torch.int32)
        if m > 4:
            ids[m // 2, -1] = -1  # an excluded route (MLP-sync padding rows)
        weights = torch.rand((m, top_k), dtype=torch.float32, device=device, generator=g)
        weights = weights / weights.sum(-1, keepdim=True)
        runs = []
        for _ in range(max(args.repeats, 1)):
            out = runner.run(HummingRunnerInput(hidden_states=x, topk_weights=weights,
                                                topk_ids=ids, gemm_type=HummingGemmType.INDEXED),
                             type("Q", (), {"layer": layer})(), {}).hidden_states
            runs.append(out.clone())
        torch.cuda.synchronize()
        stacked = torch.stack(runs).float()
        changed = [int(run.ne(runs[0]).sum()) for run in runs[1:]]
        differing = sum(int(c > 0) for c in changed)
        prefix = f"case{index}."
        tensors.update({prefix + "hidden": x.cpu(), prefix + "ids": ids.cpu(),
                        prefix + "weights": weights.cpu(), prefix + "out": runs[0].cpu(),
                        prefix + "lo": stacked.amin(0).to(torch.bfloat16).cpu(),
                        prefix + "hi": stacked.amax(0).to(torch.bfloat16).cpu(),
                        prefix + "differing_runs": torch.tensor([differing], dtype=torch.int64),
                        prefix + "differing_elements": torch.tensor([max(changed, default=0)],
                                                                    dtype=torch.int64)})
    tensors["config"] = torch.tensor([hidden, inter, experts, top_k], dtype=torch.int64)
    tensors["scalars"] = torch.tensor([args.swiglu_limit, args.routed_scaling_factor],
                                      dtype=torch.float64)
    save_file({k: v.contiguous() for k, v in tensors.items()}, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
