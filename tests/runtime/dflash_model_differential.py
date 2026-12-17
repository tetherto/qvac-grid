"""SGLang's unmodified draft layer/model flow with an injected attention boundary.

This qualifies backbone arithmetic/loading, not attention-cache or serving
semantics. Both sides receive the same backend outputs; Q/K/V are compared.
"""
import ast
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from numbers import Integral
from collections.abc import Sequence
from typing import Any, List, Optional, Tuple


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    manifest = os.environ.get("QVAC_GRID_TEST_DFLASH_MANIFEST")
    if "--checkpoint" in sys.argv:
        checkpoint = os.environ.get("QVAC_GRID_TEST_DFLASH_CHECKPOINT")
        if not checkpoint or not (Path(checkpoint) / "config.json").is_file():
            print("QVAC_GRID_TEST_SKIPPED: DFlash checkpoint required")
            return 77
    if not all((source, python, manifest, os.environ.get("TMPDIR"))) or not all(
            Path(p).exists() for p in (source, python, manifest)):
        print("QVAC_GRID_TEST_SKIPPED: upstream source/venv/package/workspace TMPDIR required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import torch
    from torch import nn
    from safetensors.torch import save_file
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required")
        return 77
    root = Path(source) / "python/sglang"
    hashes = {
        "srt/models/dflash.py": "c7185b4fa1db2a97aa89d1c7df6f2d259c1d18bc8e3e02e906929103960410cc",
        "srt/speculative/dflash_utils.py": "296c47d4ba6a769535767ba2aad94c558419583aa8be0f3c85db88457816c3fb",
    }
    for path, sha in hashes.items():
        if not (root / path).is_file():
            print(f"QVAC_GRID_TEST_SKIPPED: {path} absent")
            return 77
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == sha, path
    sys.path.insert(0, str(root.parent))
    from sglang.srt.layers.layernorm import RMSNorm, GemmaRMSNorm
    from sglang.srt.layers.rotary_embedding import get_rope
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.hf_transformers import get_rope_config
    from sglang.kernels.ops.speculative.dflash import dflash_grouped_conv
    from sglang.srt.layers.radix_attention import AttentionType
    from functools import partial

    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(999)
    verify_completion = "--verify-completion" in sys.argv
    prefill_completion = "--prefill-completion" in sys.argv
    context_only = "--context-only" in sys.argv or verify_completion or prefill_completion
    paged = "--paged" in sys.argv
    target_input = "--verify-input" in sys.argv

    # TP1 shared linears are F.linear. The native side uses its production
    # LinearBase modules/loaders; TP collectives are qualified separately.
    class Linear(nn.Linear):
        def __init__(self, input_size, output_size, bias=True, **kwargs):
            super().__init__(input_size, output_size, bias)
            self.input_size = input_size
        def forward(self, x):
            return super().forward(x), None

    class QKV(Linear):
        def __init__(self, hidden_size, head_size, total_num_heads, total_num_kv_heads, **kwargs):
            super().__init__(hidden_size, (total_num_heads + 2 * total_num_kv_heads) * head_size, **kwargs)

    class Merged(Linear):
        def __init__(self, hidden_size, sizes, **kwargs):
            super().__init__(hidden_size, sum(sizes), **kwargs)

    class Boundary(nn.Module):
        def __init__(self, layer_id, **kwargs):
            super().__init__()
            self.layer_id = layer_id
            self.window = kwargs["sliding_window_size"]
            self.attn_type = kwargs["attn_type"]
            self.sliding_window_size = self.window
            self.tp_q_head_num = kwargs["num_heads"]
            self.tp_k_head_num = self.tp_v_head_num = kwargs["num_kv_heads"]
            self.head_dim = self.v_head_dim = kwargs["head_dim"]
            self.scaling = kwargs["scaling"]
            self.is_cross_attention = False
            self.logit_cap = 0.0
            self.k_scale = self.v_scale = None
        def forward(self, q, k, v, batch):
            batch["qkv"][self.layer_id] = tuple(t.clone() for t in (q, k, v))
            if "paged" in batch:
                return batch["paged"].forward_extend(q, k, v, self, batch["forward"])
            return batch["attention"][self.layer_id]

    cfg_names = {"_cfg_get", "_get_text_config", "_get_dflash_config", "_parse_optional_int",
                 "_parse_dflash_is_mla", "DFlashDraftConfig", "parse_dflash_draft_config",
                 "build_target_layer_ids", "get_dflash_layer_types",
                 "get_dflash_attention_sliding_window_size", "is_nemotron_35_draft_config"}
    module = types.ModuleType("dflash_model_oracle")
    sys.modules[module.__name__] = module
    ns = module.__dict__
    ns.update(torch=torch, nn=nn, F=torch.nn.functional, Any=Any, List=List, Optional=Optional,
        Tuple=Tuple, Integral=Integral, Sequence=Sequence, dataclass=dataclasses.dataclass,
        DEFAULT_DFLASH_MASK_TOKEN="<|MASK|>", _DFLASH_ATTENTION_MODES=frozenset({"gqa", "mha", "mla"}))
    path = root / "srt/speculative/dflash_utils.py"
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in cfg_names]
    assert {n.name for n in nodes} == cfg_names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    ns.update(RMSNorm=RMSNorm, GemmaRMSNorm=GemmaRMSNorm, get_rope=get_rope,
        get_rope_config=get_rope_config, AttentionType=AttentionType, RadixAttention=Boundary,
        QKVParallelLinear=QKV, RowParallelLinear=Linear, ReplicatedLinear=Linear,
        MergedColumnParallelLinear=Merged, SiluAndMul=SiluAndMul,
        get_parallel=lambda: types.SimpleNamespace(tp_size=1), _is_npu=False, _is_cuda=True, _is_gfx95=False,
        dflash_grouped_conv=dflash_grouped_conv, partial=partial,
        DraftParallelSpec=lambda **kw: None, DraftTPExecution=types.SimpleNamespace(SINGLE_GROUP=0),
        keeps_no_quant_config=lambda *a: None, DFlashMLAAttention=type("UnusedMLA", (), {}),
        LogitsProcessorOutput=lambda **kw: types.SimpleNamespace(**kw),
        can_dflash_slice_qkv_weight=lambda m: (True, ""))
    path = root / "srt/models/dflash.py"
    names = {"DFlashAttention", "DFlashMLP", "DFlashGroupedConv", "DFlashDecoderLayer", "DFlashDraftModel",
             "_get_dflash_attention_type", "_get_dflash_layer_attention_params", "_is_plain_rmsnorm"}
    if "--draft-block" in sys.argv:
        from sglang.kernels.ops.speculative.dflash import selector_walk_triton
        from sglang.kernels.ops.sampling.topk import radix_topk
        names.update({"CandidateSelector", "DFlash2DraftModel", "_score_edges",
                      "_project_candidate_logits", "candidate_topk"})
        ns.update(selector_walk_triton=selector_walk_triton, radix_topk=radix_topk,
            get_compiler_backend=lambda: "inductor", _RANK_IDENTICAL_COMPILE_OPTIONS=None,
            is_flashinfer_available=lambda: True,
            should_apply_lm_head_quant_method=lambda *a: False,
            is_dense_head_weight=lambda w: w is not None and w.ndim == 2,
            get_bf16_gemm_backend=lambda: types.SimpleNamespace(is_cutedsl=lambda: False, is_gemv=lambda: False))
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    ns["_ROPE_DIM_SUPERSEDED_KEYS"] = frozenset({"rope_dim", "partial_rotary_factor", "mrope_section", "mrope_interleaved"})
    assert {n.name for n in nodes} == names
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), str(path), "exec"), ns)

    class Config(types.SimpleNamespace):
        def get_text_config(self):
            return getattr(self, "text_config", self)

    def write_tensors(path, values):
        save_file({k: v.detach().cpu().contiguous().clone() for k, v in values.items()}, str(path))

    if "--checkpoint" in sys.argv:
        from dflash_checkpoint_fixtures import run_checkpoint
        block_forward = "--draft-block" in sys.argv
        return run_checkpoint(root, Path(checkpoint), ns["DFlash2DraftModel" if block_forward else "DFlashDraftModel"], Config,
                              write_tensors, sys.argv[1], manifest, torch, block_forward=block_forward)

    with tempfile.TemporaryDirectory(prefix="dflash-backbone-") as directory:
        directory = Path(directory)
        for case, (rows, width, layers, conv, bias, scale, alias) in enumerate([
                (0, 128, 2, True, False, None, 0),
                (1, 128, 2, False, False, None, 0),
                (7, 256, 3, True, True, .75, 1),
                (16, 5120, 1, True, False, None, 2),
                (64, 256, 2, True, False, -1., 0),
                (7, 128, 2, True, False, None, 1)]):
            if paged or verify_completion or prefill_completion:
                rows = 64 if case in (3, 4, 5) else 8
            config = dict(fixture_verify_input=target_input, hidden_size=width, intermediate_size=width * 2,
                num_hidden_layers=layers, vocab_size=256, num_attention_heads=4,
                num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6,
                attention_bias=bias, max_position_embeddings=8192,
                layer_types=["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(layers)],
                sliding_window=128, rope_parameters={"rope_type": "default", "rope_theta": 10000., "rope_dim": 64},
                partial_rotary_factor=.25, dflash_config=dict(block_size=8,
                    target_layer_ids=[0, 2], attention_value_scale=scale))
            if conv:
                config["dflash_config"].update(conv_kernel_size=2, conv_group_size=16)
            if context_only or paged:
                # The cache integration fixtures use an existing package row
                # specialization; the backbone test does not write a cache.
                config["num_key_value_heads"] = 4
            if case == 1:
                del config["layer_types"]
                config["is_causal"] = True  # The model ignores this without layer_types.
            if case == 3:
                config.update(num_attention_heads=32, num_key_value_heads=8,
                              head_dim=128, intermediate_size=17408, is_causal=False)
                config["rope_parameters"]["rope_dim"] = 128
            if case == 5:
                config.update(hidden_act="swigluoai", swiglu_alpha=1.702, swiglu_limit=.15)
            if paged and case in (2, 4):
                config["sliding_window"] = 4
            q_size = config["num_attention_heads"] * config["head_dim"]
            kv_size = config["num_key_value_heads"] * config["head_dim"]
            path = directory / str(case); path.mkdir()
            (path / "config.json").write_text(json.dumps(config))
            model = ns["DFlashDraftModel"](Config(**config))
            for version in range(18 if verify_completion else 3):
                block = 3 if version == 1 and not paged and not verify_completion and not prefill_completion else 8
                model.set_block_size(block)
                for name, parameter in model.named_parameters():
                    if (context_only or paged) and version: continue
                    parameter.copy_(torch.randn_like(parameter) * .025)
                    if "norm.weight" in name: parameter.add_(1)
                hidden = torch.randn(rows, width) * .1
                target = torch.randn(rows, width * 2) * .1
                positions = torch.randint(0, 8192, (rows,), dtype=torch.int64)
                attention = [torch.randn(rows, q_size) * .1 for _ in range(layers)]
                batch = dict(qkv={}, attention=attention)
                if paged:
                    from dflash_paged_fixtures import prepare_paged_fixture
                    batch, positions, paged_values, caches = prepare_paged_fixture(
                        root, model, rows // block, block, version, torch, verify=target_input)
                result = model(None, positions, batch, input_embeds=hidden.clone()).hidden_states
                values = dict(hidden=hidden, target=target, positions=positions, output=result,
                    context=model.project_target_hidden(target), block=torch.tensor([block], dtype=torch.int64))
                if paged:
                    values.update(paged_values)
                    for i, cache in enumerate(caches):
                        values[f"paged_k.{i}"] = cache.k.clone()
                        values[f"paged_v.{i}"] = cache.v.clone()
                for i, layer in enumerate(model.layers):
                    values[f"attention.{i}"] = attention[i]
                    values[f"descriptor.{i}"] = torch.tensor([layer.self_attn.attn.window,
                        int(layer.self_attn.attn.attn_type == AttentionType.DECODER)], dtype=torch.int64)
                    if rows:
                        for label, tensor in zip(("q", "k", "v"), batch["qkv"][i]):
                            values[f"{label}.{i}"] = tensor
                    k, v = layer.self_attn.kv_proj_only(hidden)
                    values[f"ctx_k.{i}"] = k
                    values[f"ctx_v.{i}"] = v
                    values[f"ctx_norm.{i}"] = layer.self_attn.apply_k_norm(k)
                    values[f"ctx_rope.{i}"] = layer.self_attn.apply_k_rope(positions,
                        values[f"ctx_norm.{i}"].clone()) if rows else values[f"ctx_norm.{i}"].clone()
                version_path = path / str(version); version_path.mkdir()
                if prefill_completion:
                    from dflash_prefill_fixtures import write_prefill_fixture
                    write_prefill_fixture(root, model, target, values, version, torch)
                elif verify_completion:
                    from dflash_completion_fixtures import write_completion_fixture
                    write_completion_fixture(root, model, target, positions, values, version, torch)
                elif context_only:
                    from dflash_context_fixtures import write_context_fixture
                    write_context_fixture(root, model, target, positions, values, version, torch)
                write_tensors(version_path / "fixture.safetensors", values)
                checkpoint_path = version_path / "weights"; checkpoint_path.mkdir()
                weights = {}
                for name, parameter in model.named_parameters():
                    if alias and ".qkv_proj." in name:
                        for part, tensor in zip(("q", "k", "v"), parameter.split([q_size, kv_size, kv_size], 0)):
                            weights["model." + name.replace("qkv_proj", part + "_proj")] = tensor
                    elif alias and ".gate_up_proj." in name:
                        for part, tensor in zip(("gate", "up"), parameter.chunk(2, 0)):
                            weights["model." + name.replace("gate_up_proj", part + "_proj")] = tensor
                    elif alias == 2 and name == "fc.weight": weights["encoder.fc.weight"] = parameter
                    elif alias == 2 and name == "hidden_norm.weight": weights["encoder.output_norm_enc.weight"] = parameter
                    else: weights[("model." if alias else "") + name] = parameter
                weights["unexpected.rotary_cache"] = torch.ones(1)
                write_tensors(checkpoint_path / "model.safetensors", weights)
                if alias == 0:
                    (checkpoint_path / "model.safetensors.index.json").write_text(json.dumps({
                        "weight_map": {name: "model.safetensors" for name in weights}}))
            del model
        subprocess.run([sys.argv[1], manifest, str(directory)], check=True)
        print("6 paged draft fixtures: context injection, real T attention and native replay" if paged else
              "6 context-write fixtures" if context_only else
              "6 backbone fixtures: T flow, QKV/context, split/aliased weight reload and changed-input CUDA graphs exact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
