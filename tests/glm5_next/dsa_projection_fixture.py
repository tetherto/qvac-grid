"""Freeze SGLang IndexerKPool NoPE projections (including compiled head gates)."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.kernels.ops.quantization.act_quant_triton import act_quant
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == PIN
sources = ["python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py",
           "python/sglang/srt/layers/attention/dsa/dsa_indexer.py",
           "python/sglang/srt/layers/layernorm.py", "python/sglang/srt/layers/linear.py",
           "python/sglang/kernels/ops/quantization/hadamard.py"]
for rel in sources:
    assert (source / rel).read_bytes() == subprocess.check_output(["git", "-C", str(source), "show", f"{PIN}:{rel}"])
assert importlib.metadata.version("flashinfer-python") == "0.7.4"
torch.manual_seed(905313)
torch.set_default_dtype(torch.bfloat16)
torch.backends.cuda.matmul.allow_tf32 = False
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
tensors, records = {}, []

def save(prefix, name, t):
    tensors[prefix + name] = t.detach().cpu().contiguous().clone()

for dtype in (torch.bfloat16, torch.float16, torch.float32):
    for width in (8, 128, 256, 1024, 32768):
        prefix = f"rotate{len(records)}."
        for step in range(2):
            x = torch.randn((3, 2, width), dtype=dtype, device="cuda")
            save(prefix, f"step{step}.x", x)
            save(prefix, f"step{step}.y", rotate_activation(x))
        records.append(dict(kind="rotation", dtype=str(dtype), width=width))
rotation_count = len(records)

checkpoint = Path(os.environ["QVAC_GRID_TEST_GLM_MODEL"])
config = json.loads((checkpoint / "config.json").read_text())
config = config.get("text_config", config)
index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
real_prefix = next(k.removesuffix(".wq_b.weight") for k in sorted(index) if k.endswith(".indexer.wq_b.weight"))
cases = [(32, 128, 256, 192, 4, rows, rounded, False)
         for rows in (1, 2, 33, 257) for rounded in (False, True)]
cases += [(64, 256, 512, 256, 8, rows, False, False) for rows in (1, 17)]
cases += [(config["index_n_heads"], config["index_head_dim"], config["hidden_size"],
           config["q_lora_rank"], config["index_kpool"], rows, False, True) for rows in (1, 5, 65)]
with torch.inference_mode():
    for heads, dim, hidden, rank, pool, rows, rounded, real in cases:
        prefix = f"case{len(records)-rotation_count}."
        # Avoid initializing topology/streams: these are the original class's
        # single-stream NoPE methods on real ReplicatedLinear/LayerNorm children.
        obj = IndexerKPool.__new__(IndexerKPool)
        torch.nn.Module.__init__(obj)
        obj.n_heads, obj.head_dim, obj.rope_head_dim = heads, dim, 0
        obj.skip_rope, obj.softmax_scale = True, dim ** -0.5
        obj.wq_b = ReplicatedLinear(rank, heads * dim, bias=False, params_dtype=torch.bfloat16).cuda()
        obj.wk = ReplicatedLinear(hidden, dim, bias=False, params_dtype=torch.bfloat16).cuda()
        obj.weights_proj = ReplicatedLinear(hidden, heads, bias=False, params_dtype=torch.float32).cuda()
        obj.k_norm = LayerNorm(dim, dtype=torch.float32).cuda()
        obj.index_kpool_compress_gate = torch.nn.Parameter(torch.empty((dim, hidden), device="cuda", dtype=torch.bfloat16))
        obj.index_kpool_compress_ape = torch.nn.Parameter(torch.empty((pool, dim), device="cuda", dtype=torch.float32))
        for name, p in obj.named_parameters():
            if real:
                key = real_prefix + "." + name
                with safe_open(checkpoint / index[key], framework="pt", device="cpu") as f:
                    value = f.get_tensor(key)
            else:
                value = torch.randn_like(p) * (0.1 if name.endswith("weight") else 0.01)
                if name == "weights_proj.weight": value = value.to(torch.bfloat16)
            save(prefix, "weight." + name, value)
            p.copy_(value)
        save(prefix, "meta", torch.tensor([heads, dim, hidden, rank, pool, 128, rounded], dtype=torch.int64))
        for step in range(2):
            x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16)
            q_lora = torch.randn((rows, rank), device="cuda", dtype=torch.bfloat16)
            positions = torch.arange(rows, device="cuda", dtype=torch.int64)
            q, k, _, _ = obj._get_q_k_bf16(q_lora, x, positions, False, None)
            q_fp8, q_scale = act_quant(q, 128, "ue8m0" if rounded else None)
            # Execute the actual torch.compile-decorated head-gate code.
            head = obj._project_and_scale_head_gates(x)
            weights = obj._resolve_head_gate_weights(x, q_scale, head)
            combined = obj._resolve_head_gate_weights(x, q_scale, None)
            assert torch.equal(weights, combined), "upstream split/combined head gates differ"
            score = obj._compute_gate_score_if_missing(x, None)
            for name, t in dict(x=x, q_lora=q_lora, query=q, key=k, gate_score=score,
                                head_weights=head, q_fp8=q_fp8, q_scale=q_scale, logits_weights=weights).items():
                save(prefix, f"step{step}.{name}", t)
        records.append(dict(kind="projection", heads=heads, dim=dim, hidden=hidden, rank=rank,
                            pool=pool, rows=rows, rounded=rounded, checkpoint=real))
        print(prefix, records[-1], flush=True)

file = out / "fixture.safetensors"
save_file(tensors, file)
(out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: file.name for k in tensors}}) + "\n")
(out / "identity.json").write_text(json.dumps(dict(pin=PIN, sources={r: hashlib.sha256((source/r).read_bytes()).hexdigest() for r in sources},
    checkpoint=str(checkpoint), checkpoint_prefix=real_prefix, cases=records, rotation_count=rotation_count,
    flashinfer=importlib.metadata.version("flashinfer-python"), sha256=hashlib.sha256(file.read_bytes()).hexdigest()), indent=2) + "\n")
print(f"PASS recorded {rotation_count} rotations and {len(records)-rotation_count} pinned indexer projections", flush=True)
