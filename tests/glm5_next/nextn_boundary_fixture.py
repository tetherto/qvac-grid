"""Record SGLang's fused EH, nn.Linear and RMSNorm on real draft weights.

This isolates the NEXTN input/output boundary; no decoder/serving claim.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch
import sglang
from safetensors import safe_open
from safetensors.torch import save_file
from sglang.kernels.ops.layernorm.fused_eh_norm import fused_eh_norm
from sglang.srt.layers.layernorm import RMSNorm
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

pin = SGLANG_COMMIT
source = Path(sglang.__file__).resolve().parents[2]
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
model, root = map(Path, sys.argv[1:])
root.mkdir(parents=True, exist_ok=True)
shutil.copyfile(model / "config.json", root / "config.json")
config = json.loads((model / "config.json").read_text())
config = config.get("text_config", config)
hidden = config["hidden_size"]
prefix = f"model.language_model.layers.{config['num_hidden_layers']}."
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
weights = {}
for suffix in ("enorm.weight", "hnorm.weight", "eh_proj.weight", "shared_head.norm.weight"):
    name = prefix + suffix
    if name not in index:
        name = name.replace("model.language_model.", "model.")
    with safe_open(model / index[name], framework="pt", device="cpu") as f:
        weights[name] = f.get_tensor(name).clone()
assert all(t.dtype == torch.bfloat16 for t in weights.values())
(root / "weights").mkdir(exist_ok=True)
save_file(weights, root / "weights/model.safetensors")
(root / "weights/model.safetensors.index.json").write_text(json.dumps(
    dict(weight_map={name: "model.safetensors" for name in weights}))+"\n")
get = lambda suffix: next(t for name, t in weights.items() if name.endswith("." + suffix)).cuda()
enorm, hnorm = get("enorm.weight"), get("hnorm.weight")
projection = torch.nn.Linear(2*hidden, hidden, bias=False, device="cuda", dtype=torch.bfloat16)
projection.weight.data.copy_(get("eh_proj.weight"))
norm = RMSNorm(hidden, eps=config["rms_norm_eps"]).cuda().bfloat16()
norm.weight.data.copy_(get("shared_head.norm.weight"))
torch.backends.cuda.matmul.allow_tf32 = False
cases = []
weight_map = {}
for n in (0, 1, 8, 16, 17, 65, 257):
    values = {}
    for variant in range(2):
        torch.manual_seed(20000 + n*2 + variant)
        embedding = torch.randn(n, hidden, device="cuda", dtype=torch.bfloat16)
        previous = torch.randn_like(embedding)
        decoder_output = torch.randn_like(embedding)
        with torch.no_grad():
            fused = fused_eh_norm(embedding, previous, enorm, hnorm, config["rms_norm_eps"])
            projected = projection(fused)
            output = norm(decoder_output)
        values.update({f"n{n}.v{variant}.{key}": tensor.cpu().contiguous() for key, tensor in
            dict(embedding=embedding, previous=previous, fused=fused, projected=projected,
                 decoder_output=decoder_output, output=output).items()})
    file = root / f"case{n}.safetensors"
    save_file(values, file)
    weight_map.update({name: file.name for name in values})
    cases.append(dict(rows=n, sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    print("recorded", n, flush=True)
(root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map))+"\n")
files = ["srt/models/glm5_next_nextn.py", "srt/models/deepseek_nextn.py",
         "kernels/ops/layernorm/fused_eh_norm.py", "kernels/jit/csrc/elementwise/fused_eh_norm.cuh",
         "srt/layers/layernorm.py"]
(root / "identity.json").write_text(json.dumps(dict(pin=pin, hidden=hidden, cases=cases,
    torch=torch.__version__, gpu=torch.cuda.get_device_name(),
    source_sha256={f: hashlib.sha256((source/"python/sglang"/f).read_bytes()).hexdigest() for f in files},
    weights_sha256=hashlib.sha256((root/"weights/model.safetensors").read_bytes()).hexdigest()), indent=2)+"\n")
