"""Pinned image-specific routing and Engram masking with real checkpoint weights."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

venv = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV", ""))
if not (venv / "bin/python").is_file():
    raise SystemExit(77)
if Path(sys.prefix).resolve() != venv.resolve():
    raise SystemExit(subprocess.run([str(venv / "bin/python"), *sys.argv]).returncode)

model = Path(os.environ.get("QVAC_GRID_TEST_DEEPSEEK_V41_MODEL", ""))
package = Path(os.environ.get("QVAC_GRID_TEST_DEEPSEEK_PACKAGE", ""))
source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
output = Path(os.environ.get("QVAC_GRID_TEST_V41_VISION_LANGUAGE_OUTPUT", ""))
if not (model / "config.json").is_file() or not (package / "manifest.json").is_file() or not output.is_dir():
    raise SystemExit(77)
pin = SGLANG_COMMIT
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
sys.path.insert(0, str(source / "python"))
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate

assert torch.cuda.is_available()
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
config = json.loads((model / "config.json").read_text())
config = {**config.get("text_config", {}), **config}
image_id = config["image_token_id"]
assert image_id == 129264  # Fixture contract consumed by the two replay helpers.
def weight(name):
    with safe_open(model / index[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name).cuda()
def wave(shape, frequency):
    import math
    return torch.sin(torch.arange(math.prod(shape), device="cuda") * frequency).reshape(shape)
def persist(directory, values):
    directory.mkdir(exist_ok=True)
    values = {k: v.detach().cpu().contiguous() for k, v in values.items()}
    save_file(values, str(directory / "model.safetensors"))
    (directory / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: "model.safetensors" for k in values})))

bias = weight("layers.6.ffn.gate.bias").float()
bias_vl = weight("layers.6.ffn.gate.bias_vl").float()
values = {}
for rows in [1, 7, 33]:
    for label, dtype in [("i32", torch.int32), ("i64", torch.int64)]:
        logits = wave((rows, bias.numel()), .31) * 30
        logits[0, 0] = -float("inf")
        ids = torch.where(torch.arange(rows, device="cuda") % 2 == 0, image_id, 7).to(dtype)
        weights, indices = moe_fused_gate(logits, bias, topk=6, scoring_func="sqrtsoftplus",
            bias_alt=bias_vl, input_ids=ids, bias_alt_token_id=image_id, renormalize=True,
            renormalize_epsilon=1e-20, routed_scaling_factor=1.5,
            apply_routed_scaling_factor_on_output=True, sqrtsoftplus_log1p=True)
        key = f"{rows}.{label}."
        values.update({key+k: v for k, v in dict(logits=logits, bias=bias, bias_vl=bias_vl,
            input_ids=ids, weights=weights, ids=indices).items()})
persist(output / "router", values)
subprocess.run([sys.argv[1], str(output / "router"), str(package / "manifest.json"), str(package), "vision"], check=True)

qw, kw = weight("layers.1.engram.q_weight"), weight("layers.1.engram.k_weight")
hc, hidden = qw.shape
values = dict(qw=qw, kw=kw)
cases = []
for rows in [1, 7, 33]:
    for label, dtype in [("i32", torch.int32), ("i64", torch.int64)]:
        key = f"{rows}.{label}"
        ids = torch.where(torch.arange(rows, device="cuda") % 2 == 0, image_id, 7).to(dtype)
        x, kv = wave((rows, hc, hidden), .13).bfloat16(), wave((rows, (hc+1)*hidden), .27).bfloat16()
        out = fused_engram_gate(x, kv, qw, kw, config["rms_norm_eps"], 1e-6, ids, image_id)
        assert torch.equal(out[ids == image_id], x[ids == image_id])
        values.update({key+"."+k: v for k, v in dict(x=x, kv=kv, out=out, input_ids=ids).items()})
        cases.append(key)
persist(output / "engram", values)
(output / "engram/cases.txt").write_text("\n".join(cases))
(output / "engram/epsilon.txt").write_text(str(config["rms_norm_eps"]))
subprocess.run([sys.argv[2], str(output / "engram"), str(package / "manifest.json"), str(package), "tapes", "vision"], check=True)
(output / "receipt.json").write_text(json.dumps(dict(passed=True, router_exact=6, engram_exact=6,
    pin=pin, manifest_sha256=hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest()), indent=2)+"\n")
