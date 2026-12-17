"""SGLang's model load_weights plus its real linear loaders, CPU TP4.

No forward kernels or MLA post-load transformations run in this storage test.
The downstream post-load mixin is a no-op; the model iterator is unchanged.
"""
import ast
from collections import OrderedDict
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True

import torch
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

root = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
if not (root / "python/sglang/srt/models/glm5_next.py").is_file():
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
    sys.exit(77)
pin = SGLANG_COMMIT
assert subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() == pin
sys.path.insert(0, str(root / "python"))
from sglang.srt.layers import linear as L
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.model_loader.weight_utils import default_weight_loader
# load_weights skips _prepare_fused_decode_layers unless self is this class;
# the stand-in below is not.
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

raw = subprocess.check_output(["git", "-C", str(root), "show", f"{pin}:python/sglang/srt/models/glm5_next.py"], text=True)
cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == "Glm5NextForConditionalGeneration")
load_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_weights")
stacked = next(n.value for n in ast.walk(load_fn) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "stacked_params_mapping" for t in n.targets))
rows = ast.literal_eval(stacked)
got_rows = subprocess.check_output([sys.argv[1], "--mapping"], text=True).splitlines()
assert got_rows == [f"{a} {b} {c}" for a, b, c in rows]
env = dict(torch=torch, Iterable=object, Tuple=object,
           FusedMoE=FusedMoE, Glm5NextForConditionalGeneration=Glm5NextForConditionalGeneration,
           vision_utils=SimpleNamespace(pad_vit_attn_dummy_heads=lambda config, name, t: t),
           default_weight_loader=default_weight_loader,
           DeepseekV2WeightLoaderMixin=SimpleNamespace(post_load_weights=lambda *a, **k: None))
# Resolve annotations using the standard typing names.
exec("from typing import *", env)
exec(compile(ast.Module(body=[load_fn], type_ignores=[]), "pinned glm5_next.load_weights", "exec"), env)

def digest(t):
    h = 14695981039346656037
    for b in t.detach().contiguous().view(torch.uint8).reshape(-1).tolist():
        h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
    return h

expected = []
for rank in range(4):
    L._resolve_linear_group = lambda *a, **k: L._LogicalGroup(rank, 4)
    params = OrderedDict()
    sources = {}
    def add(layer, prefix):
        params.update((prefix + "." + name, p) for name, p in layer.named_parameters())
    def source(name, shape, dtype=torch.float32):
        n = 1
        for d in shape: n *= d
        sources["model.language_model." + name] = (torch.arange(n, dtype=torch.float32).remainder(17) + sum(name.encode()) % 23).reshape(shape).to(dtype)
    def parameter(name, shape, loader=None, dtype=torch.float32):
        p = torch.nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        p.weight_loader = loader or default_weight_loader
        params[name] = p
        return p
    kda, dsa = "model.layers.0.self_attn.", "model.layers.3.self_attn."
    repeated = L.MergedColumnParallelRepeatedLinear(8, [16, 16, 16, 4], [4, 4], params_dtype=torch.float32)
    batched = L.ColumnParallelBatchedLinear(2, 4, 16, torch.float32)
    add(repeated, kda + "fused_qkvbfg_a_proj")
    add(batched, kda + "fused_fg_b_proj")
    for n in ["q_proj", "k_proj", "v_proj"]: source("layers.0.self_attn." + n + ".weight", [16, 8])
    for n in ["b_proj", "f_a_proj", "g_a_proj"]: source("layers.0.self_attn." + n + ".weight", [4, 8])
    for n in ["f_b_proj", "g_b_proj"]: source("layers.0.self_attn." + n + ".weight", [16, 4])
    conv = L.MergedColumnParallelLinear(4, [16, 16, 16], bias=False, params_dtype=torch.float32)
    conv.weight.data = conv.weight.data.unsqueeze(1)
    add(conv, kda + "qkv_conv1d")
    for n in ["q_conv1d", "k_conv1d", "v_conv1d"]: source("layers.0.self_attn." + n + ".weight", [16, 1, 4])
    parameter(kda + "A_log", [1, 1, 1, 1], lambda p, t: p.data.copy_(t.narrow(2, rank, 1)))
    source("layers.0.self_attn.A_log", [4])
    mla = L.ReplicatedLinear(8, 8, bias=False, params_dtype=torch.float32)
    add(mla, dsa + "fused_qkv_a_proj_with_mqa")
    source("layers.3.self_attn.q_a_proj.weight", [6, 8])
    source("layers.3.self_attn.kv_a_proj_with_mqa.weight", [2, 8])
    quant = ModelOptFp4Config(True, group_size=16, exclude_modules=[], packed_modules_mapping={})
    dense = L.MergedColumnParallelLinear(32, [32, 32], bias=False, params_dtype=torch.float32, quant_config=quant)
    # Derived buffers do not participate in the checkpoint layout.
    for n in ["weight", "weight_scale", "weight_scale_2", "input_scale"]:
        params["model.layers.0.mlp.gate_up_proj." + n] = getattr(dense, n)
    for p in ["gate_proj", "up_proj"]:
        prefix = "layers.0.mlp." + p + "."
        source(prefix + "weight", [32, 16], torch.uint8)
        source(prefix + "weight_scale", [32, 2], torch.float8_e4m3fn)
        source(prefix + "weight_scale_2", [1])
        source(prefix + "input_scale", [1])
    parameter("model.layers.0.hc_attn_fn", [8])
    source("layers.0.hc_attn_fn", [8])
    parameter("visual.blocks.0.attn.qkv_proj.weight", [8, 8])
    sources["model.visual.blocks.0.attn.qkv.weight"] = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    # Exercise the real gate/up and down partition loaders without
    # initializing an execution backend or a distributed process group.
    expert = SimpleNamespace(quant_config=quant, moe_tp_rank=rank, moe_tp_size=4,
        use_padded_loading=False, use_presharded_weights=False, use_triton_kernels=False,
        moe_runner_config=SimpleNamespace(is_gated=True),
        quant_method=SimpleNamespace(load_up_proj_weight_first=False))
    def expert_loader(p, t, name, shard_id, expert_id):
        loader = FusedMoE._load_w2 if shard_id == "w2" else FusedMoE._load_w13
        loader(expert, p.data[expert_id], 1 if shard_id == "w2" else 0, shard_id, t)
    parameter("model.layers.3.mlp.experts.w13_weight", [2, 8, 16], expert_loader, torch.uint8)
    parameter("model.layers.3.mlp.experts.w2_weight", [2, 32, 2], expert_loader, torch.uint8)
    for e in range(2):
        for p in ["gate_proj", "up_proj"]: source(f"layers.3.mlp.experts.{e}.{p}.weight", [16, 16], torch.uint8)
        source(f"layers.3.mlp.experts.{e}.down_proj.weight", [32, 8], torch.uint8)
    model = SimpleNamespace(config=SimpleNamespace(n_routed_experts=2, num_hidden_layers=4, num_nextn_predict_layers=1),
        num_fused_shared_experts=0, fuse_qkv_a_proj=True, quant_config=None,
        named_parameters=lambda: params.items(), mm_config=None)
    sources["model.layers.4.self_attn.q_a_proj.weight"] = torch.empty(0)
    sources["model.layers.0.self_attn.rotary_emb.inv_freq"] = torch.empty(0)
    sources["model.hc_head.weight"] = torch.empty(0)
    with torch.no_grad():
        env["load_weights"](model, sorted(sources.items(), reverse=True))
    for name, p in sorted(params.items()): expected.append(f"{rank} {name} {digest(p)}")
    expected.append(f"{rank} repeated.forward {digest(repeated(torch.arange(24, dtype=torch.float32).reshape(3, 8)))}")
    expected.append(f"{rank} batched.forward {digest(batched(torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)))}")
    fused_params = {}
    for name, shape in [("w13_weight", [3, 8, 16]), ("w2_weight", [3, 32, 2])]:
        p = torch.nn.Parameter(torch.empty(shape, dtype=torch.uint8), requires_grad=False)
        p.weight_loader = expert_loader
        fused_params["model.layers.3.mlp.experts." + name] = p
    for p in ["gate_proj", "up_proj"]: source("layers.3.mlp.shared_experts." + p + ".weight", [16, 16], torch.uint8)
    source("layers.3.mlp.shared_experts.down_proj.weight", [32, 8], torch.uint8)
    model.num_fused_shared_experts = 1
    model.named_parameters = lambda: fused_params.items()
    with torch.no_grad():
        env["load_weights"](model, ((n, t) for n, t in sources.items() if "layers.3.mlp.experts." in n or "layers.3.mlp.shared_experts." in n))
    expected.append(f"{rank} fused_shared.w13 {digest(fused_params['model.layers.3.mlp.experts.w13_weight'])}")
    expected.append(f"{rank} fused_shared.w2 {digest(fused_params['model.layers.3.mlp.experts.w2_weight'])}")
actual = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert actual == expected, [(a, b) for a, b in zip(actual, expected) if a != b]
print(f"PASS {len(rows)} pinned mappings, {len(expected)} TP4 loader/forward tensor hashes")
