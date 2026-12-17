"""Record SGLang's NVFP4 Marlin preprocessing, real TP4 and padding cases.

Run with claimed GPUs; arguments: MODEL OUTPUT_DIR. Native replay requires
only the existing repack AOT artifact, no serving support.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch
from safetensors import safe_open
from safetensors.torch import save_file
import sglang
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_nvfp4_layer_for_marlin
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

model, out = map(Path, sys.argv[1:3])
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
pin = SGLANG_COMMIT
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
root = Path(sglang.__file__).resolve().parent
assert root == (source/'python/sglang').resolve(), "fixture must import the pinned checkout"
hashes = {}
for name in ['srt/layers/quantization/marlin_utils_fp4.py',
             'srt/layers/quantization/modelopt_quant.py']:
    actual = (root/name).read_bytes()
    assert actual == subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:python/sglang/{name}"]), name
    hashes[name] = hashlib.sha256(actual).hexdigest()
print(json.dumps(dict(source_sha256=hashes)), flush=True)
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
cfg = json.loads((model / "config.json").read_text())["text_config"]
first_dense = next(i for i in range(cfg["num_hidden_layers"]) if i < cfg["first_k_dense_replace"])
first_moe = next(i for i in range(cfg["num_hidden_layers"]) if i >= cfg["first_k_dense_replace"] and i % cfg.get("moe_layer_freq", 1) == 0)
records, tensors = [], {}
def read(name):
    with safe_open(model / index[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)
def record(weight, scales, global_scale, label, dtype=torch.bfloat16):
    n, k = weight.shape[0], weight.shape[1] * 2
    layer = SimpleNamespace(weight=weight.cuda(), weight_scale=scales.cuda(),
        weight_global_scale=global_scale.cuda(), params_dtype=dtype,
        output_size_per_partition=n, input_size_per_partition=k,
        quant_config=SimpleNamespace(group_size=16))
    prefix = f"case{len(records)}."
    tensors.update({prefix + "weight": weight, prefix + "scales": scales,
                    prefix + "global": global_scale.to(dtype)})
    prepare_nvfp4_layer_for_marlin(layer)
    for suffix, value in [("weight", layer.weight), ("scales", layer.weight_scale),
                          ("global", layer.weight_global_scale), ("workspace", layer.workspace)]:
        tensors[prefix + "expected_" + suffix] = value.detach().cpu().contiguous()
    records.append(dict(label=label, n=n, k=k, dtype=str(dtype)))
for rank in range(4):
    for layer_id, shared in [(first_dense, False), (first_moe, True)]:
        prefix = f"model.language_model.layers.{layer_id}.mlp." + ("shared_experts." if shared else "")
        for down in [False, True]:
            projections = ["down_proj"] if down else ["gate_proj", "up_proj"]
            dim = 1 if down else 0
            weights, scales, globals_ = [], [], []
            for proj in projections:
                w, s = read(prefix + proj + ".weight"), read(prefix + proj + ".weight_scale")
                weights.append(w.chunk(4, dim)[rank].contiguous())
                scales.append(s.chunk(4, dim)[rank].contiguous())
                globals_.append(read(prefix + proj + ".weight_scale_2").reshape(-1))
            record(torch.cat(weights), torch.cat(scales), torch.cat(globals_).max(),
                   f"tp4-rank{rank}-{prefix}-{'down' if down else 'gate_up'}")
for n, k, dtype in [(928, 4096, torch.bfloat16), (64, 80, torch.float16), (128, 64, torch.bfloat16)]:
    weight = torch.arange(n * k // 2, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(n, k // 2)
    scales = (torch.arange(n * k // 16, dtype=torch.float32).remainder(16) + 1).to(torch.float8_e4m3fn).reshape(n, k // 16)
    record(weight, scales, torch.tensor(0.125), "synthetic-padding", dtype)
out.mkdir(parents=True, exist_ok=True)
path = out / "fixture.safetensors"
save_file(tensors, path)
(out / "model.safetensors.index.json").write_text(json.dumps({
    "weight_map": {name: path.name for name in tensors}}) + "\n")
(out / "identity.json").write_text(json.dumps(dict(pin=pin, model=str(model), cases=records,
    sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2) + "\n")
print(f"PASS recorded {len(records)} pinned Marlin fixtures")
