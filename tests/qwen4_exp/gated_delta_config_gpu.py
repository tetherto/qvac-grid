"""Synthetic checkpoint coverage for the configured GDN model adapter."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

try:
    import torch
    from safetensors.torch import save_file
except ImportError as error:
    print(f"SKIP: {error}")
    sys.exit(77)

binary, model, common_ops, manifest = sys.argv[1:]
if not os.environ.get("TMPDIR"):
    print("SKIP: TMPDIR must name a test scratch directory")
    sys.exit(77)
base = json.loads((Path(model) / "config.json").read_text())
torch.manual_seed(105)
cases = [(64, 128, 1, "swish"), (128, 64, 2, "sigmoid"),
         (256, 128, 4, "silu"), (128, 256, 1, "sigmoid")]
with tempfile.TemporaryDirectory(prefix="gdn-config-", dir=os.environ["TMPDIR"]) as work:
    for key_dim, value_dim, tp, activation in cases:
        config = copy.deepcopy(base)
        text = config.get("text_config", config)
        text.update(hidden_size=64, linear_num_key_heads=4, linear_num_value_heads=12,
                    linear_key_head_dim=key_dim, linear_value_head_dim=value_dim,
                    linear_conv_kernel_dim=3, rms_norm_eps=1e-5, output_gate_type=activation)
        path = Path(work) / f"k{key_dim}-v{value_dim}-tp{tp}"
        path.mkdir()
        (path / "config.json").write_text(json.dumps(config))
        kw, vw = 4 * key_dim, 12 * value_dim
        def weight(*shape):
            return (torch.randn(shape) * 0.05).to(torch.bfloat16)
        tensors = {"in_proj_qkv.weight": weight(2 * kw + vw, 64),
                   "in_proj_z.weight": weight(vw, 64),
                   "in_proj_b.weight": weight(12, 64), "in_proj_a.weight": weight(12, 64),
                   "out_proj.weight": weight(64, vw), "conv1d.weight": weight(2 * kw + vw, 1, 3),
                   "A_log": torch.zeros(12), "dt_bias": weight(12),
                   "norm.weight": torch.ones(value_dim, dtype=torch.bfloat16)}
        tensors = {"model.language_model.layers.0.linear_attn." + k: v for k, v in tensors.items()}
        save_file(tensors, path / "model.safetensors")
        (path / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {}, "weight_map": {k: "model.safetensors" for k in tensors}}))
        print(f"case K={key_dim} V={value_dim} TP={tp} gate={activation}", flush=True)
        subprocess.run([binary, str(path), common_ops, manifest, str(tp), "3", "triton"], check=True)
print(f"status=pass configured_adapter_cases={len(cases)}")
