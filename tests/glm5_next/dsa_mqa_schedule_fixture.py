"""Record DeepGEMM's SM90 paged-MQA scheduler, including changed inputs."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import torch
import deep_gemm
from safetensors.torch import save_file

assert importlib.metadata.version("sgl-deep-gemm") == "0.2.3.post2"
assert torch.cuda.get_device_capability() == (9, 0)
torch.manual_seed(905313)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
tensors, cases = {}, []
for batch in (1, 2, 26, 31, 32, 33, 65, 257, 2048, 2049):
    for next_n in (1, 2, 3, 5):
        prefix = f"case{len(cases)}."
        for step in range(2):
            lengths = torch.randint(1, 262145, (batch, max(1, next_n)), device="cuda", dtype=torch.int32)
            lengths.flatten()[::7] = 1  # padded/empty pooled rows are clamped to 1
            metadata = deep_gemm.get_paged_mqa_logits_metadata(lengths, 64, deep_gemm.get_num_sms())
            for name, t in dict(lengths=lengths, schedule=metadata).items():
                tensors[prefix + f"step{step}." + name] = t.cpu().contiguous().clone()
        cases.append(dict(batch=batch, next_n=next_n))
file = out / "fixture.safetensors"
save_file(tensors, file)
(out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: file.name for k in tensors}}) + "\n")
header = Path(deep_gemm.__file__).parent / "include/deep_gemm/scheduler/sm90_paged_mqa_logits.cuh"
(out / "identity.json").write_text(json.dumps(dict(deep_gemm=importlib.metadata.version("sgl-deep-gemm"),
    header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(), num_sms=deep_gemm.get_num_sms(),
    cases=cases, sha256=hashlib.sha256(file.read_bytes()).hexdigest()), indent=2) + "\n")
print(f"PASS recorded {len(cases)} Hopper paged-MQA schedule cases", flush=True)
