"""CPU checks for the sglang_kda_mtp_verify runtime recipe (nv_cutedsl KDA verify).

Always: the sidecar registers the recipe, the spec pins it and the native
caller requests the same recipe, source and entrypoint. With
QVAC_GRID_TEST_UPSTREAM_SOURCE (an SGLang checkout): its kernel's entry
signature, argument tuple and selection contract still match the native caller.
"""
import ast
import json
import os
import re
from pathlib import Path

root = Path(__file__).resolve().parents[2]
tool = ast.parse((root / "tools/aot/cute_dsl_kernels.py").read_text())
recipes = next(node.value for node in tool.body if isinstance(node, ast.Assign)
               and any(getattr(t, "id", None) == "RECIPES" for t in node.targets))
names = {k.value: v.id for k, v in zip(recipes.keys, recipes.values)}
assert names.get("sglang_kda_mtp_verify") == "recipe_sglang_kda_mtp_verify", names
recipe = next(n for n in tool.body if isinstance(n, ast.FunctionDef)
              and n.name == "recipe_sglang_kda_mtp_verify")
recipe_text = ast.unparse(recipe)
for needle in ("function_name='kda_mtp_verify'", "--enable-tvm-ffi", "use_tvm_ffi_env_stream=True",
               "CACHE_RING=bool(p.get('cache_ring'))",
               "SEPARATE_RING_INDEX=bool(p.get('cache_ring'))", "APPLY_ONORM='onorm_eps' in p", "assumed_align=16",
               "_block_threads"):
    assert needle in recipe_text, needle

spec = json.loads((root / "kernels/specs/cute_dsl_kernels.json").read_text())["kernels"]
entry = [e for e in spec if e["recipe"] == "sglang_kda_mtp_verify"]
assert len(entry) == 1, entry
entry = entry[0]
assert entry["symbols"] == ["__tvm_ffi_kda_mtp_verify"]
assert entry["source"] == "python/sglang/kernels/ops/attention/kda_decode_mtp.py"
assert "package" not in entry and "output" not in entry, "runtime compile only, never packaged"
runtime = next(e for e in spec if e["recipe"] == "cute_dsl_runtime")
assert entry["dependencies"]["nvidia-cutlass-dsl"] == runtime["dependencies"]["nvidia-cutlass-dsl"]

native = (root / "src/layers/attention/kda_cutedsl_verify.cpp").read_text()
assert '"sglang_kda_mtp_verify"' in native and '"kda_mtp_verify"' in native
assert entry["source"] in native
assert "nv_cutedsl" in (root / "src/models/glm5_next/glm5_next_runtime_config.cpp").read_text()
print("sglang_kda_mtp_verify recipe registration passed")

upstream = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
if not upstream:
    print("upstream drift checks skipped: QVAC_GRID_TEST_UPSTREAM_SOURCE unset")
    raise SystemExit(0)
python = Path(upstream) / "python/sglang"
kernel = ast.parse((python / "kernels/ops/attention/kda_decode_mtp.py").read_text())
run = next(n for n in kernel.body if isinstance(n, ast.FunctionDef) and n.name == "_run_kda_decode_mtp_dspark")
params = [a.arg for a in run.args.args]
assert len(params) == 29 + 11, params
assert params[22:29] == ["ring_rawv", "ring_rawk", "ring_g", "ring_beta", "onorm_g",
                         "onorm_weight", "ring_indices"], params[22:29]
assert params[29:] == ["scale", "H", "N", "NUM_SPEC", "BLOCK_THREADS", "lower_bound",
                       "CACHE_RING", "SEPARATE_RING_INDEX", "APPLY_ONORM", "onorm_eps",
                       "stream"], params[29:]
wrapper = next(n for n in kernel.body if isinstance(n, ast.FunctionDef) and n.name == "fused_kda_decode_mtp_dspark")
args = next(n.value for n in ast.walk(wrapper) if isinstance(n, ast.Assign)
            and any(getattr(t, "id", None) == "args" for t in n.targets))
assert isinstance(args, ast.Tuple) and len(args.elts) == 29, "argument tuple changed"
order = [ast.unparse(e) for e in args.elts]
assert order[:22] == ["recurrent_state", "x_q", "x_k", "x_v", "w_q", "w_k", "w_v", "cs_q", "cs_k",
                      "cs_v", "A_log", "g", "dt_bias", "beta", "out", "intermediate_ssm",
                      "intermediate_state_indices", "intermediate_conv_q", "intermediate_conv_k",
                      "intermediate_conv_v", "ssm_state_indices", "cu_seqlens"], order
# With the rings and output norm off, the native caller passes the reference
# wrapper's placeholders, including ssm_state_indices for the ring index.
assert order[22:] == ["replayssm_rawv if cache_ring else intermediate_conv_q",
                      "replayssm_rawk if cache_ring else intermediate_conv_q",
                      "replayssm_g if cache_ring else intermediate_conv_q",
                      "replayssm_beta if cache_ring else intermediate_conv_q[..., 0]",
                      "onorm_gate if apply_onorm else x_v", "onorm_weight if apply_onorm else dt_bias",
                      "replayssm_ring_indices if separate_ring_index else ssm_state_indices"], order[22:]
imports = [(n.module, [a.name for a in n.names]) for n in kernel.body
           if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("sglang.")]
assert imports == [("sglang.kernels.arch", ["current_arch"]),
                   ("sglang.kernels.jit.cute_aot_cache", ["get_jit_cache"])], imports
backend = (python / "srt/layers/attention/linear/kda_backend.py").read_text()
contract = backend[backend.index("def _can_run_dspark_cutedsl_mtp"):backend.index("def _run_dspark_cutedsl_mtp")]
for needle in ("get_device_capability()[0] != 10", "2 <= draft_token_num <= 8",
               "layer.bias is not None or layer.lower_bound is None", "layer.conv_weights.dtype != torch.float32",
               "conv_states.shape[-2] != 3", "retrieve_parent_token is not None"):
    assert needle in contract, needle
hook = (python / "srt/arg_groups/glm5_next_hook.py").read_text()
assert re.search(r'linear_attn_verify_backend="nv_cutedsl"', hook) and "is_sm100" in hook
print("pinned kda_decode_mtp / contract / GLM hook drift checks passed")
