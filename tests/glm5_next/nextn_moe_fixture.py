"""Real NEXTN BF16 experts through SGLang's ordinary Triton MoE pipeline."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import sglang
from safetensors import safe_open
from safetensors.torch import save_file
from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import outplace_fused_experts
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import get_moe_configs, try_get_optimal_moe_config
from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.srt.runtime_context import get_parallel, publish
from sglang.srt.server_args import prepare_server_args
from sglang.srt.layers.layernorm import RMSNorm
from sglang.kernels.ops.layernorm.fused_eh_norm import fused_eh_norm
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

pin = SGLANG_COMMIT
source = Path(sglang.__file__).resolve().parents[2]
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
model, root = map(Path, sys.argv[1:3])
speculative_live = sys.argv[3:] == ["--speculative-live"]
live = speculative_live or sys.argv[3:] == ["--live"]
decoder = live or sys.argv[3:] == ["--decoder"]
assert len(sys.argv) == 3 or decoder
torch.set_default_dtype(torch.bfloat16)
torch.set_grad_enabled(False)
args = prepare_server_args(["--model-path",str(model),"--tp-size","4"])
args.resolve_once()
publish(args,role="scheduler")
get_parallel().override_permanently(tp_group=None, attn_cp_size=1, attn_dcp_size=1)
root.mkdir(parents=True, exist_ok=True)
cfg = json.loads((model / "config.json").read_text())["text_config"]
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
base = f"model.language_model.layers.{cfg['num_hidden_layers']}.mlp."

def read(name):
    with safe_open(model / index[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)

gate, bias = read(base + "gate.weight").cuda(), read(base + "gate.e_score_correction_bias").float().cuda()
assert gate.dtype == torch.bfloat16
torch.backends.cuda.matmul.allow_tf32 = False
if decoder:
    block = base.removesuffix("mlp.")
    norms = {}
    for name in ("input_layernorm", "post_attention_layernorm", "shared_head.norm", "enorm", "hnorm"):
        norm = RMSNorm(cfg["hidden_size"],eps=cfg["rms_norm_eps"]).cuda().bfloat16()
        norm.weight.data.copy_(read(block+name+".weight"))
        norms[name] = norm
    boundary_projection = torch.nn.Linear(2*cfg["hidden_size"],cfg["hidden_size"],bias=False,device="cuda",dtype=torch.bfloat16)
    boundary_projection.weight.data.copy_(read(block+"eh_proj.weight"))
records = []
for tp, rank in [(4, r) for r in range(4)]:
    weights = []
    for projection in ("gate_proj", "up_proj", "down_proj"):
        values = []
        for expert in range(cfg["n_routed_experts"] + cfg["n_shared_experts"]):
            prefix = f"experts.{expert}." if expert < cfg["n_routed_experts"] else "shared_experts."
            value = read(base + prefix + projection + ".weight")
            assert value.dtype == torch.bfloat16
            values.append(value.chunk(tp, 1 if projection == "down_proj" else 0)[rank].contiguous())
        weights.append(torch.stack(values))
    w13 = torch.cat(weights[:2], dim=1).cuda()
    w2 = weights[2].cuda()
    del weights, values
    n = cfg["moe_intermediate_size"] // tp
    e = w2.shape[0]
    configs = {kind: get_moe_configs(e, n, None, down_moe=kind == "down") for kind in ("up", "down")}
    assert configs == dict(up=None, down=None), "record tuned maps in the package before replay"
    if live:
        from nextn_live_attention import LiveAttention
        attention = LiveAttention(cfg,read,base.removesuffix("mlp."),tp,rank,source)
        if speculative_live:
            attention.cases = LiveAttention.speculative_cases
    tensors, cases = {}, []
    for case in (range(len(attention.cases)) if live else (0, 1, 4, 8, 16, 17, 32, 33, 65, 257, 512)):
        rows = sum(attention.cases[case][2]) if live else case
        for variant in (0, 1):
            torch.manual_seed(22000 + case * 2 + variant)
            cache_inputs = attention.prepare(case,variant) if live else {}
            cache_inputs = {k:v.cpu().contiguous().clone() for k,v in cache_inputs.items()}
            x = torch.randn(rows, cfg["hidden_size"], device="cuda", dtype=torch.bfloat16)
            extra = {}
            if decoder:
                embedding, previous = x, torch.randn_like(x)
                projected = boundary_projection(fused_eh_norm(embedding,previous,norms["enorm"].weight,norms["hnorm"].weight,cfg["rms_norm_eps"]))
                attention_input = norms["input_layernorm"](projected)
                if live:
                    attention_output,cache_outputs = attention.forward(attention_input)
                    cache_inputs.update({k:v.cpu().contiguous().clone() for k,v in cache_outputs.items()})
                else:
                    attention_output = torch.randn_like(x)
                x,residual = norms["post_attention_layernorm"](attention_output.clone(),projected.clone())
                extra = dict(embedding=embedding,previous=previous,projected=projected,attention_input=attention_input,
                    attention_output=attention_output,ffn_residual=residual.clone())
            logits = (tiny_gemm_bf16(x, gate, out_dtype=torch.float32) if 0 < rows <= 16
                      else linear_bf16_fp32(x, gate) if rows else torch.empty(0,gate.shape[0],device="cuda",dtype=torch.float32))
            if rows:
                weights, ids = biased_grouped_topk_gpu(x, logits, bias, cfg["num_experts_per_tok"] + cfg["n_shared_experts"],
                    cfg["norm_topk_prob"], cfg["n_group"], cfg["topk_group"], cfg["n_shared_experts"],
                    cfg["routed_scaling_factor"], False)
                y = outplace_fused_experts(x,w13,w2,weights,ids,filter_expert=False,
                    routed_scaling_factor=cfg["routed_scaling_factor"],swiglu_limit=cfg["swiglu_limit"])
            else:
                weights = torch.empty(0,cfg["num_experts_per_tok"]+cfg["n_shared_experts"],device="cuda",dtype=torch.float32)
                ids = weights.int()
                y = x.clone()
            if decoder:
                extra["ffn_output"] = y.clone()
                y,residual = norms["shared_head.norm"](y,residual)
                extra["final_residual"] = residual
            key = f"case{case}.v{variant}." if live else f"n{rows}.v{variant}."
            tensors.update({key + name: value.cpu().contiguous() for name,value in
                dict(input=x,logits=logits,weights=weights,ids=ids,output=y,**extra,**cache_inputs).items()})
        cases.append(dict(case=case,rows=rows,config=try_get_optimal_moe_config(w13.shape,w2.shape,ids.shape[1],None,rows)))
    directory = root / f"tp{tp}rank{rank}"
    directory.mkdir(exist_ok=True)
    save_file(tensors,directory/"model.safetensors")
    (directory/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k:"model.safetensors" for k in tensors}))+"\n")
    records.append(dict(tp=tp,rank=rank,cases=cases,sha256=hashlib.sha256((directory/"model.safetensors").read_bytes()).hexdigest()))
    if live: del attention
    del tensors,w13,w2,weights
    torch.cuda.empty_cache()
    print(f"recorded tp={tp} rank={rank}",flush=True)
files = ["srt/models/deepseek_v2.py", "srt/layers/quantization/unquant.py",
         "srt/layers/moe/moe_runner/triton_utils/fused_moe.py", "srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py",
         "kernels/ops/moe/fused_moe_triton_kernels.py"]
if live:
    files += [
        "srt/models/deepseek_common/attention_forward_methods/forward_mla.py",
        "srt/models/deepseek_common/attention_forward_methods/forward_mha.py",
        "srt/layers/attention/dsa_backend.py", "srt/layers/attention/dsa/dsa_indexer_kpool.py",
        "srt/layers/attention/dsa/kpool_plan.py", "srt/layers/attention/dsa/kpool_fp8_index.py",
        "kernels/ops/attention/flash_attention.py", "kernels/ops/attention/flash_attention_v3.py"]
for f in files:
    rel = "python/sglang/" + f
    assert (source/rel).read_bytes() == subprocess.check_output(["git","-C",str(source),"show",f"{pin}:{rel}"])
(root/"identity.json").write_text(json.dumps(dict(pin=pin,records=records,torch=torch.__version__,
    gpu=torch.cuda.get_device_name(),model=str(model),decoder=decoder,live=live,
    live_cases=(LiveAttention.speculative_cases if speculative_live else LiveAttention.cases) if live else None,
    helper_sha256=hashlib.sha256(Path(__file__).with_name("nextn_live_attention.py").read_bytes()).hexdigest() if live else None,
    collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    source_sha256={f:hashlib.sha256((source/"python/sglang"/f).read_bytes()).hexdigest() for f in files}),indent=2)+"\n")
