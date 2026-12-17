"""Real NVFP4 checkpoint storage via SGLang's model/linear loaders at TP4.

Only selected component parameters are instantiated; this is not a full model
or a serving claim. MLA post-load transforms and vision head padding are outside
this storage differential (the latter is identity for these source tensors).
"""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.dont_write_bytecode = True
import torch
from safetensors import safe_open
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

binary, model = sys.argv[1], Path(sys.argv[2])
# NVFP4 MoE layout: marlin loads w13 as [gate; up], trtllm (load_up_proj_weight_first) as [up; gate].
layout = sys.argv[3] if len(sys.argv) > 3 else "marlin"
assert layout in ("marlin", "trtllm"), layout
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
if not (source / "python/sglang/srt/models/glm5_next.py").is_file():
    print("QVAC_GRID_TEST_SKIPPED: pinned source missing")
    sys.exit(77)
pin = SGLANG_COMMIT
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
sys.path.insert(0, str(source / "python"))
from sglang.srt.layers import linear as L
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.model_loader.weight_utils import default_weight_loader
# load_weights skips _prepare_fused_decode_layers unless self is this class;
# the stand-in below is not.
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

raw = subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:python/sglang/srt/models/glm5_next.py"], text=True)
cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == "Glm5NextForConditionalGeneration")
fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_weights")
env = dict(torch=torch, FusedMoE=FusedMoE, default_weight_loader=default_weight_loader,
    Glm5NextForConditionalGeneration=Glm5NextForConditionalGeneration,
    vision_utils=SimpleNamespace(pad_vit_attn_dummy_heads=lambda config, name, t: t),
    DeepseekV2WeightLoaderMixin=SimpleNamespace(post_load_weights=lambda *a, **k: None))
exec("from typing import *", env)
exec(compile(ast.Module(body=[fn], type_ignores=[]), "pinned glm5_next.load_weights", "exec"), env)
root_cfg = json.loads((model / "config.json").read_text())
cfg = root_cfg["text_config"]
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
def read(name):
    with safe_open(model / index[name], framework="pt", device="cpu") as f: return f.get_tensor(name)
def original(name): return "model.language_model." + name[6:] if name.startswith("model.") else name
def digest(t):
    h = 14695981039346656037
    # A C loop in numpy avoids iterating millions of Python tensor elements.
    # FNV is deliberately the same wire hash as the native replay, independent
    # of tensor dtype serialization support in numpy.
    for b in memoryview(t.detach().contiguous().view(torch.uint8).numpy()).cast("B"):
        h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
    return h
torch.set_default_dtype(torch.bfloat16)
expected = []
for rank in range(4):
    L._resolve_linear_group = lambda *a, **k: L._LogicalGroup(rank, 4)
    params, names, layers = {}, set(), []
    def add(layer, prefix):
        layers.append(layer)
        params.update((prefix + "." + n, p) for n, p in layer.named_parameters())
    def add_sources(module):
        for suffix in ["weight", "weight_scale", "weight_scale_2", "input_scale"]:
            name = original(module + "." + suffix)
            if name in index: names.add(name)
    def parameter(name, shape, dtype, loader=default_weight_loader):
        p = torch.nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        p.weight_loader = loader
        params[name] = p
    lin = cfg["linear_attn_config"]
    kda = f"model.layers.{lin['kda_layers'][0]}.self_attn."
    dsa = f"model.layers.{lin['full_attn_layers'][0]}.self_attn."
    h, hd, heads = cfg["hidden_size"], lin["head_dim"], lin["num_heads"]
    projection = hd * heads
    add(L.MergedColumnParallelRepeatedLinear(h, [projection] * 3 + [heads], [hd, hd]), kda + "fused_qkvbfg_a_proj")
    add(L.ColumnParallelBatchedLinear(2, hd, projection, torch.bfloat16), kda + "fused_fg_b_proj")
    for p in ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj", "f_b_proj", "g_b_proj"]: add_sources(kda + p)
    conv = L.MergedColumnParallelLinear(lin["short_conv_kernel_size"], [projection] * 3, bias=False, params_dtype=torch.float32)
    conv.weight.data = conv.weight.data.unsqueeze(1)
    add(conv, kda + "qkv_conv1d")
    for p in ["q_conv1d", "k_conv1d", "v_conv1d"]: add_sources(kda + p)
    parameter(kda + "A_log", [1, 1, heads // 4, 1], torch.float32,
              lambda p, t: p.data.copy_(t.narrow(2, rank * heads // 4, heads // 4)))
    parameter(kda + "dt_bias", [projection // 4], torch.float32,
              lambda p, t: p.data.copy_(t.narrow(0, rank * projection // 4, projection // 4)))
    names.update([original(kda + "A_log"), original(kda + "dt_bias")])
    add(L.ReplicatedLinear(h, cfg["q_lora_rank"] + cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"], bias=False), dsa + "fused_qkv_a_proj_with_mqa")
    add_sources(dsa + "q_a_proj"); add_sources(dsa + "kv_a_proj_with_mqa")
    quant = ModelOptFp4Config.from_config(root_cfg["quantization_config"])
    quant.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    for shared in [False, True]:
        prefix = f"model.layers.{cfg['first_k_dense_replace'] if shared else 0}.mlp." + ("shared_experts." if shared else "")
        intermediate = cfg["moe_intermediate_size"] * cfg["n_shared_experts"] if shared else cfg["intermediate_size"]
        for layer, suffix in [(L.MergedColumnParallelLinear(h, [intermediate] * 2, bias=False, quant_config=quant, prefix=prefix + "gate_up_proj"), "gate_up_proj"),
                              (L.RowParallelLinear(intermediate, h, bias=False, quant_config=quant, prefix=prefix + "down_proj", reduce_results=False), "down_proj")]:
            layers.append(layer)
            for n in ["weight", "weight_scale", "weight_scale_2", "input_scale"]: params[prefix + suffix + "." + n] = getattr(layer, n)
        for p in ["gate_proj", "up_proj", "down_proj"]: add_sources(prefix + p)
    for name in [kda[:kda.index("self_attn.")] + "hc_attn_fn", "model.visual.blocks.0.attn.qkv.weight"]:
        src = name if name.startswith("model.visual") else original(name)
        tensor = read(src)
        dst = "visual.blocks.0.attn.qkv_proj.weight" if name.startswith("model.visual") else name
        parameter(dst, tensor.shape, tensor.dtype)
        names.add(src)
    prefix = f"model.layers.{cfg['first_k_dense_replace']}.mlp."
    expert = SimpleNamespace(quant_config=quant, moe_tp_rank=rank, moe_tp_size=4,
        use_padded_loading=False, use_presharded_weights=False, use_triton_kernels=False,
        moe_runner_config=SimpleNamespace(is_gated=True), quant_method=SimpleNamespace(load_up_proj_weight_first=layout == "trtllm"))
    def expert_loader(p, t, name, shard_id, expert_id):
        target = p.data[expert_id]
        if target.numel() == (2 if shard_id != "w2" else 1) and t.numel() == 1:
            if shard_id != "w2": target = target[0 if shard_id == "w1" else 1]
            target.copy_(t.reshape(target.shape))
        else:
            loader = FusedMoE._load_w2 if shard_id == "w2" else FusedMoE._load_w13
            loader(expert, target, 1 if shard_id == "w2" else 0, shard_id, t)
    for down in [False, True]:
        for suffix in ["weight", "weight_scale", "weight_scale_2", "input_scale"]:
            src = original(prefix + "experts.0." + ("down_proj." if down else "gate_proj.") + suffix)
            tensor = read(src)
            shape = list(tensor.shape) or [1]
            if len(shape) > 1: shape[1 if down else 0] //= 4
            if not down: shape[0] *= 2
            parameter(prefix + ("experts.w2_" if down else "experts.w13_") + suffix, [1] + shape, tensor.dtype, expert_loader)
            names.add(src)
            if not down: names.add(original(prefix + "experts.0.up_proj." + suffix))
    obj = SimpleNamespace(config=SimpleNamespace(**cfg), num_fused_shared_experts=0,
        fuse_qkv_a_proj=True, quant_config=quant, named_parameters=lambda: params.items(), mm_config=None)
    with torch.no_grad(): env["load_weights"](obj, ((n, read(n)) for n in sorted(names, reverse=True)))
    for name, p in sorted(params.items()): expected.append(f"{rank} {name} {digest(p)}")
actual = subprocess.check_output([binary, str(model), layout], text=True).splitlines()
assert actual == expected, [(a, b) for a, b in zip(actual, expected) if a != b]
print(f"PASS {len(expected)} real-checkpoint TP4 parameter hashes; KDA/DSA, NVFP4 dense/shared/routed, mHC/vision namespaces")
