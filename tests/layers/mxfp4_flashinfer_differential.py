#!/usr/bin/env python3
"""Compare native MXFP4 W4A16 preparation/execution to installed FlashInfer."""
import json
import argparse
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import tempfile
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def routing_oracle(root, tensors, upstream_venv):
    """Exercise the pinned router, including the tiny-GEMM boundary."""
    from safetensors.torch import load_file, save_file
    names = ("route_gate_hash", "route_gate_biased", "route_mapping", "route_bias",
             "row_counts", "top_k", "route_scale")
    inputs = {name: tensors[name] for name in names}
    inputs.update({f"x{rows}": tensors[f"x{rows}"] for rows in tensors["row_counts"].tolist()})
    save_file(inputs, root / "routing-input.safetensors")
    subprocess.run([str(upstream_venv / "bin/python"), "-c", r'''
import pathlib, subprocess, sys
import torch, sglang
from safetensors.torch import load_file, save_file
from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.moe.dsv4 import hash_topk
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.srt.models.deepseek_common.utils import tiny_router_gemm_max_tokens
revision = subprocess.check_output(['git', '-C', str(pathlib.Path(sglang.__file__).parent),
                                    'rev-parse', 'HEAD'], text=True).strip()
assert revision == sys.argv[2], revision
root = pathlib.Path(sys.argv[1])
t = load_file(root / 'routing-input.safetensors', device='cuda')
out = {}
for rows in t['row_counts'].tolist():
    x = t[f'x{rows}']
    for mode in ('hash', 'biased'):
        gate = t[f'route_gate_{mode}']
        limit = tiny_router_gemm_max_tokens(num_experts=gate.shape[0],
                    hidden_size=gate.shape[1], weight_dtype=gate.dtype)
        logits = (tiny_gemm_bf16(x, gate, out_dtype=torch.float32)
                  if rows <= limit else linear_bf16_fp32(x, gate))
        scale = t['route_scale'].item()
        if mode == 'hash':
            ids = torch.arange(rows, device='cuda') % t['route_mapping'].shape[0]
            weights, experts = hash_topk(logits, ids, t['route_mapping'], 0, scale)
            weights = weights * scale
        else:
            weights, experts = moe_fused_gate(logits, t['route_bias'],
                t['top_k'].item(), scoring_func='sqrtsoftplus', renormalize=True,
                routed_scaling_factor=scale, apply_routed_scaling_factor_on_output=True)
        for name, value in (('logits', logits), ('weights', weights), ('ids', experts)):
            out[f'route_{mode}_{name}{rows}'] = value.cpu().contiguous()
save_file(out, root / 'routing-output.safetensors')
print('pinned checkpoint hash/biased routing oracle generated', flush=True)
''', str(root), SGLANG_COMMIT], check=True)
    tensors.update(load_file(root / "routing-output.safetensors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        help="compare layer-0 checkpoint TP loading as well as execution")
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--upstream-venv", type=Path)
    args = parser.parse_args()
    if args.checkpoint:
        args.model_config = args.checkpoint / "config.json"
        if args.upstream_venv is None:
            parser.error("--checkpoint requires --upstream-venv")
    import torch
    from safetensors.torch import save_file
    from flashinfer.fused_moe import (
        cutlass_fused_moe, interleave_moe_weights_for_sm90_mixed_gemm,
        interleave_moe_scales_for_sm90_mixed_gemm,
    )
    from flashinfer.fused_moe.core import ActivationType
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket_uncapped
    manifest = json.loads(Path(os.environ["QVAC_GRID_TEST_MXFP4_MANIFEST"]).read_text())
    recipe = next(r for r in manifest["flashinfer_modules"] if r["operation"] == "fused_moe_mxfp4")
    target_abi = recipe.get("selectors", {}).get("run_moe_abi")
    assert target_abi == "nvfp4_4over6_v1", target_abi
    # The public wrapper accepts a recipe object; its internal custom op
    # converts that to the trailing integer run_moe ABI argument.
    has_recipe = "nvfp4_4over6" in inspect.signature(cutlass_fused_moe).parameters
    assert has_recipe, "pinned FlashInfer cutlass_fused_moe lacks nvfp4_4over6"
    tuning = json.loads((Path(os.environ["QVAC_GRID_TEST_MXFP4_ARTIFACTS"]) /
                         "mxfp4_tuning.json").read_text())["flashinfer_moe"]
    # Reuse a verified sidecar module when supplied; all preparation/runner
    # Python stays FlashInfer's. This avoids compiling the same sources twice.
    if provenance := os.environ.get("QVAC_GRID_TEST_MXFP4_MODULE_JSON"):
        from types import SimpleNamespace
        import tvm_ffi
        import flashinfer.fused_moe.core as core
        metadata = json.loads(Path(provenance).read_text())
        binary = Path(metadata["path"])
        assert hashlib.sha256(binary.read_bytes()).hexdigest() == metadata["sha256"]
        module = tvm_ffi.load_module(str(binary))
        core.gen_cutlass_fused_moe_sm90_module = lambda *args: SimpleNamespace(
            build_and_load=lambda: module)

    torch.manual_seed(507)
    e, h, i, top_k, limit = 4, 256, 128, 2, 7.0
    tp_sizes, row_counts = (1, 2), (1, 8, 33)
    if args.model_config:
        config = json.loads(args.model_config.read_text())
        if args.tp_size <= 0 or config["moe_intermediate_size"] % args.tp_size:
            raise ValueError("model intermediate size must divide TP size")
        e, h = config["n_routed_experts"], config["hidden_size"]
        i = config["moe_intermediate_size"] // args.tp_size
        top_k, limit = config["num_experts_per_tok"], config["swiglu_limit"]
        tp_sizes, row_counts = (args.tp_size,), (1, 8, 16, 17, 33, 512)
    tensors = {
        "tp_sizes": torch.tensor(tp_sizes), "row_counts": torch.tensor(row_counts),
        "top_k": torch.tensor(top_k), "swiglu_limit": torch.tensor(limit),
    }
    def record(name, value):
        tensors[name] = value.detach().cpu().contiguous()
        return value
    if args.checkpoint:
        # Use the method Fp8Config actually selects for DeepSeek FP4 experts.
        # Generic Mxfp4MoEMethod has a different scaling contract.
        policy = subprocess.check_output([
            str(args.upstream_venv / "bin/python"), "-c",
            "import json, pathlib, subprocess, sglang; "
            "from sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe "
            "import Mxfp4FlashinferCutlassMoEMethod as Method; "
            "revision=subprocess.check_output(['git','-C',str(pathlib.Path(sglang.__file__).parent),"
            "'rev-parse','HEAD'],text=True).strip(); "
            f"assert revision=={SGLANG_COMMIT!r}, revision; "
            "print(json.dumps({'fuse':Method.fuse_routed_scaling_factor_in_topk}))",
        ], text=True)
        fuse_routed_scale = json.loads(policy.strip().splitlines()[-1])["fuse"]
        record("fuse_routed_scale", torch.tensor(fuse_routed_scale))
        print(f"pinned DeepSeek FlashInfer TopK scaling policy: {fuse_routed_scale}", flush=True)
    w13 = record("w13", torch.randint(0, 256, (e, 2*i, h//2), device="cuda", dtype=torch.uint8))
    w2 = record("w2", torch.randint(0, 256, (e, h, i//2), device="cuda", dtype=torch.uint8))
    s13 = record("s13", torch.randint(120, 125, (e, 2*i, h//32), device="cuda", dtype=torch.uint8))
    s2 = record("s2", torch.randint(120, 125, (e, h, i//32), device="cuda", dtype=torch.uint8))
    if args.checkpoint:
        from safetensors import safe_open
        index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
        rank = args.tp_size - 1
        def checkpoint_tensor(*names):
            name = next(name for name in names if name in index["weight_map"])
            with safe_open(args.checkpoint / index["weight_map"][name],
                           framework="pt", device="cpu") as shard:
                return shard.get_tensor(name).contiguous()
        biased_layer = config["num_hash_layers"]
        for mode, layer in (("hash", 0), ("biased", biased_layer)):
            tensors[f"route_gate_{mode}"] = checkpoint_tensor(
                f"model.layers.{layer}.mlp.gate.weight", f"layers.{layer}.ffn.gate.weight")
        tensors["route_mapping"] = checkpoint_tensor(
            "model.layers.0.mlp.topk.tid2eid", "layers.0.ffn.gate.tid2eid").int()
        tensors["route_bias"] = checkpoint_tensor(
            f"model.layers.{biased_layer}.mlp.gate.e_score_correction_bias",
            f"layers.{biased_layer}.ffn.gate.bias")
        tensors["route_scale"] = torch.tensor(config["routed_scaling_factor"])
        def expert_tensor(expert, projection, suffix):
            name = f"model.layers.0.mlp.experts.{expert}.{projection}.{suffix}"
            if name not in index["weight_map"]:
                checkpoint_projection = {"gate_proj": "w1", "down_proj": "w2",
                                         "up_proj": "w3"}[projection]
                checkpoint_suffix = "scale" if suffix == "weight_scale_inv" else suffix
                name = f"layers.0.ffn.experts.{expert}.{checkpoint_projection}.{checkpoint_suffix}"
            with safe_open(args.checkpoint / index["weight_map"][name],
                           framework="pt", device="cpu") as shard:
                value = shard.get_tensor(name).view(torch.uint8)
            axis = 1 if projection == "down_proj" else 0
            return value.chunk(args.tp_size, dim=axis)[rank].contiguous()
        def stacked(projections, suffix):
            return torch.stack([torch.cat([
                expert_tensor(expert, projection, suffix) for projection in projections
            ], dim=0) for expert in range(e)]).cuda()
        w13 = record("w13", stacked(("gate_proj", "up_proj"), "weight"))
        w2 = record("w2", stacked(("down_proj",), "weight"))
        s13 = record("s13", stacked(("gate_proj", "up_proj"), "weight_scale_inv"))
        s2 = record("s2", stacked(("down_proj",), "weight_scale_inv"))
    swap = lambda x: torch.cat(x.chunk(2, dim=1)[::-1], dim=1)
    p13 = record("packed13", interleave_moe_weights_for_sm90_mixed_gemm(swap(w13), "fp4"))
    p2 = record("packed2", interleave_moe_weights_for_sm90_mixed_gemm(w2, "fp4"))
    q13 = record("scale13", interleave_moe_scales_for_sm90_mixed_gemm(swap(s13)))
    q2 = record("scale2", interleave_moe_scales_for_sm90_mixed_gemm(s2))
    for rows in row_counts:
        x = record(f"x{rows}", torch.randn(rows, h, device="cuda", dtype=torch.bfloat16))
        ids = record(f"ids{rows}", torch.randn(rows, e, device="cuda").topk(top_k).indices.int())
        scores = record(f"scores{rows}", torch.randn(rows, top_k, device="cuda").softmax(-1))
        if args.checkpoint and fuse_routed_scale:
            scores = record(f"scores{rows}", scores * config["routed_scaling_factor"])
        for tp in tp_sizes:
            out = torch.empty_like(x)
            shapes = [[h], list(p13.shape), [0], list(p2.shape), [0]]
            extras = list(map(str, ("torch.bfloat16", "torch.uint8", "torch.bfloat16",
                top_k, tp, 1, 1, False, False, True, False, False, False,
                torch.cuda.get_device_capability()[0] >= 9, 3, False, False)))
            matched = [r for r in tuning if r["shapes"] == shapes and r["extras"] == extras]
            bucket = min(map_to_hybrid_bucket_uncapped(rows),
                         max((r["m_bucket"] for r in matched), default=rows))
            profiles = [next((r["tactic"] for r in matched
                             if r["m_bucket"] == bucket and
                             r["op"] == f"trtllm::fused_moe::gemm{stage}"), -1)
                        for stage in (1, 2)]
            cutlass_fused_moe(input=x, token_selected_experts=ids,
                token_final_scales=scores, fc1_expert_weights=p13, fc2_expert_weights=p2,
                output_dtype=torch.bfloat16, quant_scales=[q13.view(torch.int32), q2.view(torch.int32)],
                swiglu_limit=torch.full((e,), limit, device="cuda"), tp_size=tp, tp_rank=tp-1,
                use_w4_group_scaling=True, use_fused_finalize=False,
                activation_type=ActivationType.Swiglu, output=out,
                profile_ids=profiles)
            record(f"out{tp}_{rows}", out)
            if args.checkpoint:
                shared = record(f"shared{rows}", torch.randn_like(x))
                record(f"combined{rows}", shared.clone().add_(
                    out, alpha=1.0 if fuse_routed_scale else config["routed_scaling_factor"]))
    # TMPDIR is required by the CTest registration; keep artifacts off system tmp.
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"], prefix="mxfp4-") as root:
        root = Path(root)
        if args.checkpoint:
            routing_oracle(root, tensors, args.upstream_venv)
        save_file(tensors, root / "model.safetensors")
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {}, "weight_map": {name: "model.safetensors" for name in tensors}}))
        (root / "config.json").write_text("{}")
        command = [args.replay, str(root), os.environ["QVAC_GRID_TEST_MXFP4_MANIFEST"],
                   os.environ["QVAC_GRID_TEST_MXFP4_ARTIFACTS"]]
        if args.checkpoint:
            command.append(str(args.checkpoint))
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
