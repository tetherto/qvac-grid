#!/usr/bin/env python3
"""Record pinned TRT-LLM NVFP4 preparation and routed eager/graph outputs."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--routing", choices=("routed", "bypassed"), default="routed")
    args = parser.parse_args()
    import sglang
    from sglang.srt.layers.quantization import modelopt_quant
    from sglang.srt.layers.quantization import utils as quant_utils
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as runner
    from flashinfer.fused_moe import trtllm_fp4_block_scale_moe, trtllm_fp4_block_scale_routed_moe
    assert importlib.metadata.version("flashinfer-python") == "0.7.4"

    root = Path(sglang.__file__).resolve().parents[2]
    sources = {}
    for module in (modelopt_quant, quant_utils, runner):
        path = Path(inspect.getfile(module))
        rel = str(path.relative_to(root))
        expected = subprocess.check_output(["git", "-C", str(root), "show", f"{PIN}:{rel}"])
        assert path.read_bytes() == expected, f"modified pinned source: {path}"
        sources[rel] = hashlib.sha256(expected).hexdigest()
    torch.manual_seed(93)
    tensors, cases = {}, 0
    geometries = [(8 + shared, h, i, shared)
        for h, i in ((512, 256), (4096, 384), (4096, 768))
        for shared in (0,)]
    for e, h, i, shared in geometries:
        for shared_global in (False, True):
            raw = dict(
                w13=torch.randint(0, 256, (e, 2*i, h//2), device="cuda", dtype=torch.uint8),
                w2=torch.randint(0, 256, (e, h, i//2), device="cuda", dtype=torch.uint8),
                s13=(torch.rand((e, 2*i, h//16), device="cuda") * .25 + .125).to(torch.float8_e4m3fn),
                s2=(torch.rand((e, h, i//16), device="cuda") * .25 + .125).to(torch.float8_e4m3fn),
                g13=torch.rand((e,) if shared_global else (e, 2), device="cuda") * .125 + .125,
                g2=torch.rand(e, device="cuda") * .125 + .125,
                input13=torch.rand((e, 2), device="cuda") * .25 + .25,
                input_scale2=torch.rand(e, device="cuda") * .25 + .25,
            )
            a1, a2 = raw["input13"].max().float(), raw["input_scale2"].max().float()
            g1, g1_up = modelopt_quant._compute_gemm1_alphas(raw["g13"], a1, True)
            layer = SimpleNamespace(w13_weight=raw["w13"].clone(), w2_weight=raw["w2"].clone(),
                w13_weight_scale=raw["s13"].clone(), w2_weight_scale=raw["s2"].clone(),
                w2_input_scale_quant=(1/a2).float(), g1_alphas=g1, g1_alphas_up=g1_up,
                moe_runner_config=SimpleNamespace(is_gated=True, activation="silu"))
            runner.align_fp4_moe_weights_for_flashinfer_trtllm(layer)
            # Include unclamped and finite-clamp forms. The latter is converted
            # to GEMM1 quantized units exactly as ModelOpt does.
            limit = None if shared_global else .5
            clamp = None if limit is None else (limit/g1).float()
            for m in (0, 1, 8, 33, 512):
                prefix = f"case{cases}."
                case = dict(raw)
                case.update(w13_prepared=layer.w13_weight, w2_prepared=layer.w2_weight,
                    s13_prepared=layer.w13_weight_scale, s2_prepared=layer.w2_weight_scale,
                    limit=torch.tensor([-1. if limit is None else limit]))
                if args.routing == "bypassed":
                    case["shared"] = torch.tensor([shared])
                for repeat in (0, 1):
                    suffix = "2" if repeat else ""
                    x = torch.randn((m, h), device="cuda", dtype=torch.bfloat16) * .25
                    ids = torch.randint(e, (m, 2), device="cuda", dtype=torch.int32)
                    scores = torch.rand((m, 2), device="cuda", dtype=torch.float32)
                    if args.routing == "bypassed":
                        logits = torch.randn((m, e-shared), device="cuda", dtype=torch.float32)
                        bias = torch.randn((e-shared,), device="cuda", dtype=torch.float32) * .1
                    if m:
                        packed, sf = runner.quantize_hidden_states_fp4(x, (1/a1).float())
                        kwargs = dict(
                            hidden_states=packed, hidden_states_scale=sf,
                            gemm1_weights=layer.w13_weight, gemm1_weights_scale=layer.w13_weight_scale,
                            gemm1_bias=None, gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=clamp,
                            gemm2_weights=layer.w2_weight, gemm2_weights_scale=layer.w2_weight_scale,
                            gemm2_bias=None, output1_scale_scalar=layer.g1_scale_c,
                            output1_scale_gate_scalar=g1, output2_scale_scalar=(a2*raw["g2"]).float(),
                            num_experts=e, top_k=2+shared, intermediate_size=i,
                            local_expert_offset=0, local_num_experts=e,
                            do_finalize=True, enable_pdl=runner.trtllm_moe_enable_pdl(m),
                            tune_max_num_tokens=1 << (m-1).bit_length())
                        if args.routing == "bypassed":
                            # Same public fused-router entry and arguments as
                            # pinned fused_experts_none_to_flashinfer_trtllm_fp4.
                            output = trtllm_fp4_block_scale_moe(
                                routing_logits=logits, routing_bias=bias,
                                n_group=1, topk_group=1, routed_scaling_factor=1.75,
                                routing_method_type=2, **kwargs)[0]
                        else:
                            output = trtllm_fp4_block_scale_routed_moe(
                                topk_ids=(ids, scores), routing_bias=None,
                                n_group=0, topk_group=0, routed_scaling_factor=None,
                                routing_method_type=1, **kwargs)[0]
                    else:
                        output = torch.empty_like(x)
                    case.update({k+suffix: v for k, v in dict(input=x, ids=ids, scores=scores, output=output).items()})
                    if args.routing == "bypassed":
                        case.update({"logits"+suffix: logits, "bias"+suffix: bias})
                for name, value in case.items():
                    tensors[prefix+name] = value.cpu().contiguous()
                cases += 1
    args.output.mkdir(parents=True, exist_ok=True)
    # Clones are required because repeated cases share immutable weight tensors.
    path = args.output / "model.safetensors"
    save_file({k: v.clone() for k, v in tensors.items()}, str(path))
    (args.output / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: path.name for name in tensors}}))
    (args.output / "source.json").write_text(json.dumps(dict(upstream=PIN,
        gpu=torch.cuda.get_device_name(), cases=cases, routing=args.routing, sources=sources,
        flashinfer_source_sha256=hashlib.sha256(Path(inspect.getfile(inspect.unwrap(trtllm_fp4_block_scale_moe))).read_bytes()).hexdigest(),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
