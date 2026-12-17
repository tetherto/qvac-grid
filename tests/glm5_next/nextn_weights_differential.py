"""NEXTN namespaces and BF16 TP storage against unchanged pinned loaders.

No forward, absorption or serving parity is inferred from this CPU test.
"""
import ast
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

sys.dont_write_bytecode = True
source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
if not (source / "python/sglang/srt/models/glm5_next_nextn.py").is_file():
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
    sys.exit(77)
pin = SGLANG_COMMIT
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
sys.path.insert(0, str(source / "python"))
import torch
from sglang.srt.layers import linear as L
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.model_loader.weight_utils import default_weight_loader


def method(filename, classname, name):
    raw = subprocess.check_output(["git", "-C", str(source), "show",
                                   f"{pin}:python/sglang/srt/models/{filename}.py"], text=True)
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == classname)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


env = dict(torch=torch, FusedMoE=FusedMoE, default_weight_loader=default_weight_loader,
           DeepseekV2WeightLoaderMixin=SimpleNamespace(post_load_weights=lambda *a, **kw: None))
exec("from typing import *", env)
exec(compile(ast.Module(body=[method("glm5_next", "Glm5NextForConditionalGeneration", "load_weights")],
                        type_ignores=[]), "pinned glm5_next.load_weights", "exec"), env)
target_load = env["load_weights"]
env["Glm5NextForConditionalGeneration"] = SimpleNamespace(load_weights=target_load)
exec(compile(ast.Module(body=[method("glm5_next_nextn", "Glm5NextForConditionalGenerationNextN", "load_weights")],
                        type_ignores=[]), "pinned glm5_next_nextn.load_weights", "exec"), env)
nextn_load = env["load_weights"]


def digest(tensor):
    h = 14695981039346656037
    for byte in tensor.detach().contiguous().view(torch.uint8).reshape(-1).tolist():
        h = ((h ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return h


expected = []
cases = 0
for tp in (1, 2, 4):
    for rank, alias, shared, fused_a, reverse in product(range(tp), (False, True), (False, True), (False, True), (False, True)):
        L._resolve_linear_group = lambda *a, **kw: L._LogicalGroup(rank, tp)
        params, sources, modules = {}, {}, []
        layers, hidden, intermediate, experts = 12, 8, 16, 2

        def add(layer, name):
            modules.append(layer)
            params.update((name + "." + key, value) for key, value in layer.named_parameters())

        def source_tensor(suffix, shape, dtype=torch.bfloat16):
            n = 1
            for size in shape:
                n *= size
            prefix = "model.language_model.layers." if alias else "model.layers."
            sources[f"{prefix}{layers}.{suffix}"] = (torch.arange(n, dtype=torch.float32).remainder(17) + sum(suffix.encode()) % 23).reshape(shape).to(dtype)

        def parameter(name, shape, loader=default_weight_loader):
            p = torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16), requires_grad=False)
            p.weight_loader = loader
            params[name] = p

        opts = dict(bias=False, params_dtype=torch.bfloat16)
        add(L.ReplicatedLinear(2 * hidden, hidden, **opts), "model.eh_proj")
        source_tensor("eh_proj.weight", [hidden, 2 * hidden])
        for name in ("enorm", "hnorm", "shared_head.norm", "decoder.input_layernorm", "decoder.post_attention_layernorm"):
            parameter("model." + name + ".weight", [hidden])
            source_tensor(name.removeprefix("decoder.") + ".weight", [hidden])
        attention = "model.decoder.self_attn."
        if fused_a:
            add(L.ReplicatedLinear(hidden, 8, **opts), attention + "fused_qkv_a_proj_with_mqa")
        else:
            add(L.ReplicatedLinear(hidden, 6, **opts), attention + "q_a_proj")
            add(L.ReplicatedLinear(hidden, 2, **opts), attention + "kv_a_proj_with_mqa")
        source_tensor("self_attn.q_a_proj.weight", [6, hidden])
        source_tensor("self_attn.kv_a_proj_with_mqa.weight", [2, hidden])
        add(L.ColumnParallelLinear(6, 16, **opts), attention + "q_b_proj")
        add(L.ColumnParallelLinear(2, 32, **opts), attention + "kv_b_proj")
        add(L.RowParallelLinear(16, hidden, reduce_results=False, **opts), attention + "o_proj")
        source_tensor("self_attn.q_b_proj.weight", [16, 6])
        source_tensor("self_attn.kv_b_proj.weight", [32, 2])
        source_tensor("self_attn.o_proj.weight", [hidden, 16])
        if not shared:
            add(L.MergedColumnParallelLinear(hidden, [intermediate, intermediate], **opts), "model.decoder.mlp.shared_experts.gate_up_proj")
            add(L.RowParallelLinear(intermediate, hidden, reduce_results=False, **opts), "model.decoder.mlp.shared_experts.down_proj")
        for proj in ("gate_proj", "up_proj"):
            source_tensor("mlp.shared_experts." + proj + ".weight", [intermediate, hidden])
        source_tensor("mlp.shared_experts.down_proj.weight", [hidden, intermediate])
        expert = SimpleNamespace(quant_config=None, moe_tp_rank=rank, moe_tp_size=tp,
            use_padded_loading=False, use_presharded_weights=False, use_triton_kernels=False,
            moe_runner_config=SimpleNamespace(is_gated=True), quant_method=SimpleNamespace(load_up_proj_weight_first=False))

        def expert_loader(p, tensor, name, shard_id, expert_id):
            loader = FusedMoE._load_w2 if shard_id == "w2" else FusedMoE._load_w13
            loader(expert, p.data[expert_id], 1 if shard_id == "w2" else 0, shard_id, tensor)

        parameter("model.decoder.mlp.experts.w13_weight", [experts + shared, 2 * intermediate // tp, hidden], expert_loader)
        parameter("model.decoder.mlp.experts.w2_weight", [experts + shared, hidden, intermediate // tp], expert_loader)
        for expert_id in range(experts):
            for proj in ("gate_proj", "up_proj"):
                source_tensor(f"mlp.experts.{expert_id}.{proj}.weight", [intermediate, hidden])
            source_tensor(f"mlp.experts.{expert_id}.down_proj.weight", [hidden, intermediate])
        for name in ("model.layers.1.eh_proj.weight", "model.layers.120.eh_proj.weight", "model.layers.13.eh_proj.weight",
                     "model.embed_tokens.weight", "lm_head.weight", "model.visual.weight",
                     "model.layers.12.embed_tokens.weight", "model.layers.12.shared_head.head.weight",
                     "model.layers.12.self_attn.rotary_emb.inv_freq", "model.layers.12.hc_head.weight"):
            sources[name] = torch.empty(0)
        obj = SimpleNamespace(config=SimpleNamespace(n_routed_experts=experts, num_hidden_layers=layers, num_nextn_predict_layers=1),
            num_fused_shared_experts=int(shared), fuse_qkv_a_proj=fused_a, quant_config=None,
            named_parameters=lambda: params.items(), model=SimpleNamespace(decoder=SimpleNamespace(self_attn=SimpleNamespace(kv_b_proj=True))))
        with torch.no_grad():
            nextn_load(obj, sorted(sources.items(), reverse=reverse))
        for name, value in sorted(params.items()):
            expected.append(f"{tp} {rank} {int(alias)} {int(shared)} {int(fused_a)} {int(reverse)} {name} {digest(value)}")
        cases += 1

actual = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert actual == expected, (len(actual), len(expected), [(a, b) for a, b in zip(actual, expected) if a != b][:8])
print(f"PASS {cases} NEXTN TP1/2/4 loader cases; {len(expected)} byte hashes; shared-expert/QKV fusion, aliases, order and exclusions")
