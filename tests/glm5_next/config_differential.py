"""Constructor differential against the pinned source, no GPU or imports of kernels."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

probe = sys.argv[1]
source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
path = source / "python/sglang/srt/configs/glm5_next.py"
if not path.is_file():
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
    sys.exit(77)
pin = SGLANG_COMMIT
raw = subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:python/sglang/srt/configs/glm5_next.py"], text=True)
# Execute the pinned constructor/classes unchanged. PretrainedConfig's generic
# kwargs storage is the only stand-in; no native resolution code is copied.
class Base:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
tree = ast.parse(raw)
nodes = [n for n in tree.body if isinstance(n, (ast.Assign, ast.ClassDef))]
env = dict(PretrainedConfig=Base, GlmOcrVisionConfig=Base,
           KimiLinearCacheParams=object, KimiLinearStateShape=object)
exec("from typing import *", env)
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
cases = [{}, {"hidden_size": 1024, "num_hidden_layers": 8},
    {"hidden_size": 1024, "text_config": {"hidden_size": 2048, "num_hidden_layers": 4}},
    {"text_config": {"num_hidden_layers": 4, "layer_types": ["deepseek_sparse_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention"]}},
    {"text_config": {"linear_lower_bound": -5, "rope_parameters": {"rope_theta": 42, "partial_rotary_factor": 0.5}}},
    {"text_config": {"gate_lower_bound": -3, "linear_lower_bound": -5, "rope_scaling": {"factor": 2}}},
    {"quantization_config": {"quant_method": "modelopt"}, "text_config": {"quantization_config": {"quant_method": "fp8"}}}]
model = os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_MODEL")
if model:
    cases.append(json.loads((Path(model) / "config.json").read_text()))
count = 0
for case in cases:
    native = json.loads(subprocess.check_output([probe], input=json.dumps(case), text=True))
    ref = env["Glm5NextConfig"](**case).text_config
    for key, value in native.items():
        expected = getattr(ref, key)
        assert value == expected, (key, value, expected)
        count += 1
    # Geometry and layer selection are checked separately from opaque metadata.
    for layer in range(native["num_hidden_layers"]):
        assert (layer in native["linear_attn_config"]["kda_layers"]) == ref.is_kda_layer(layer)
for case in [{"text_config": {"moe_layer_freq": 0}},
             {"text_config": {"linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4, "kda_layers": [999]}}}]:
    assert subprocess.run([probe], input=json.dumps(case), text=True, capture_output=True).returncode != 0
print(f"PASS {len(cases)} pinned config cases, {count} attributes, TP4 and invalid geometry")
