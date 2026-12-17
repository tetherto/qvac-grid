"""Real pinned encoder on claimed H100 TP ranks; no inference stand-ins."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
for relative in ["models/qwen3_vl.py", "layers/attention/vision.py", "layers/linear.py",
                 "layers/conv.py", "layers/vocab_parallel_embedding.py", "layers/rotary_embedding/utils.py"]:
    path = "python/sglang/srt/" + relative
    assert (source / path).read_bytes() == subprocess.check_output(["git", "-C", str(source), "show", f"{PIN}:{path}"]), path
sys.path.insert(0, str(source / "python"))
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoProcessor
from sglang.srt.configs.qwen3_vl import Qwen3VLVisionConfig
from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
from sglang.srt.layers.attention.vision import prepare_vision_attention_metadata
from sglang.srt.layers.dp_attention import initialize_dp_attention
from sglang.srt.layers.rotary_embedding import apply_rotary_pos_emb
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_pos_emb_native_eager
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel
from sglang.srt.runtime_context import get_parallel, publish
from sglang.srt.server_args import prepare_server_args

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
model = Path(os.environ.get("QVAC_GRID_VISION_MODEL") or os.environ["QVAC_GRID_TEST_QWEN3_5_MODEL"])
rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
torch.set_default_dtype(torch.bfloat16)
torch.set_num_threads(8)
args = prepare_server_args(["--model-path", str(model), "--tp-size", str(world),
    "--enforce-disable-flashinfer-allreduce-fusion"])
args.resolve_once(); publish(args, role="scheduler")
get_parallel().override_permanently(tp_rank=rank, attn_tp_rank=rank, attn_cp_size=1)
init_distributed_environment(world_size=world, rank=rank, local_rank=rank)
initialize_model_parallel()
initialize_dp_attention(args)
cfg = json.loads((model / "config.json").read_text())
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
processor = AutoProcessor.from_pretrained(model, local_files_only=True).image_processor
records, tensors = [], {}
with torch.inference_mode(), torch.device("cuda"):
    tower = Qwen3VLMoeVisionModel(Qwen3VLVisionConfig(**cfg["vision_config"]))
    params = dict(tower.named_parameters())
    for original in sorted(index):
        name = original.removeprefix("model.")
        if not name.startswith("visual."):
            continue
        name = name.removeprefix("visual.").replace("attn.qkv.", "attn.qkv_proj.")
        p = params[name]
        with safe_open(model / index[original], framework="pt", device="cpu") as f:
            getattr(p, "weight_loader", default_weight_loader)(p, f.get_tensor(original))
    assert tower.blocks[0].attn.qkv_backend_name == "fa3"
    cases = [[(32, 32)], [(129, 257)], [(479, 81)], [(769, 1025)],
             [(32, 32), (129, 257)], [(32 + 3 * i, 33 + 5 * i) for i in range(8)]]
    if "--rotary-probe" in sys.argv[2:]:
        cases = cases[:1]
    for case, sizes in enumerate(cases):
        name = f"case{case}"
        images = []
        for i, (h, w) in enumerate(sizes):
            y, x = np.indices((h, w))
            rgb = np.stack([(x * 17 + y * 3 + i) % 256, (x * 7 + y * 11) % 256,
                            (x * 13 + y * 23) % 256], -1).astype(np.uint8)
            images.append(Image.fromarray(rgb))
            tensors[f"{name}.image{i}"] = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        processed = processor(images=images, return_tensors="pt", device="cpu")
        pixels, grid = processed["pixel_values"], processed["image_grid_thw"]
        grid_list = grid.tolist()
        grid_np = np.array(grid_list, dtype=np.int32)
        cu = np.repeat(grid_np[:, 1] * grid_np[:, 2], grid_np[:, 0]).cumsum(dtype=np.int32)
        cu = torch.from_numpy(np.concatenate([np.zeros(1, dtype=np.int32), cu])).cuda()
        meta = prepare_vision_attention_metadata(cu, torch.device("cuda"))
        pos = (tower.fast_pos_embed_interpolate_vectorized(grid_list) if tower._use_vectorized_pos_embed(len(grid_list))
               else tower.fast_pos_embed_interpolate_from_list(grid_list))
        cos, sin = tower.rot_pos_emb(grid_list)
        patch = tower.patch_embed(pixels.cuda())
        x = (patch + pos).unsqueeze(1)
        if "--rotary-probe" in sys.argv[2:]:
            attn = tower.blocks[0].attn
            norm = tower.blocks[0].norm1(x).transpose(0, 1)
            qkv = attn.qkv_proj(norm)[0]
            q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], -1)
            q = q.reshape(-1, attn.num_attention_heads_per_partition, attn.head_size)
            k = k.reshape(-1, attn.num_attention_kv_heads_per_partition, attn.head_size)
            full_cos, full_sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
            compiled = apply_rotary_pos_emb(q, k, full_cos, full_sin)
            eager = apply_rotary_pos_emb_native_eager(q, k, full_cos, full_sin)
            result = {axis: dict(equal=torch.equal(a, b), mismatches=int((a != b).sum()),
                max_abs=float((a.float() - b.float()).abs().max())) for axis, a, b in zip(["q", "k"], compiled, eager)}
            def fma(value, reverse):
                f = value.float()
                half = f.shape[-1] // 2
                rotated = torch.cat([-f[..., half:], f[..., :half]], -1)
                c, s = full_cos.unsqueeze(1).float(), full_sin.unsqueeze(1).float()
                return (torch.addcmul(rotated * s, f, c) if reverse else
                        torch.addcmul(f * c, rotated, s)).to(value.dtype)
            for axis, value, target in zip(["q", "k"], [q, k], compiled):
                result[axis]["addcmul_cos_product"] = int((fma(value, False) != target).sum())
                result[axis]["addcmul_sin_product"] = int((fma(value, True) != target).sum())
            print("ROTARY_COMPILED_VS_EAGER " + json.dumps(result), flush=True)
            (out / f"rotary-rank{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
        block = tower.blocks[0](x, cu, cos, sin, forward_metadata=meta)
        merger = tower.merger(block)
        output = tower(pixels, grid_list)
        for suffix, value in dict(pixels=pixels, positions=pos, cos=cos, sin=sin,
                                  patch=patch, block0=block, merger0=merger, tower=output).items():
            tensors[f"{name}.{suffix}"] = value.detach().cpu().contiguous()
        records.append(dict(name=name, grid=grid_list))
        print(f"RECORDED TP{world} rank {rank} {name} grid={grid_list}", flush=True)
save_file(tensors, str(out / f"rank{rank}.safetensors"))
if rank == 0:
    (out / "cases.json").write_text(json.dumps(records, indent=2) + "\n")
    (out / "reference.json").write_text(json.dumps(dict(pin=PIN, tp=world, torch=torch.__version__,
        processor=type(processor).__name__, backend="fa3", vit_graph=False,
        flashinfer_allreduce_fusion=False, checkpoint=str(model),
        config_sha256=hashlib.sha256((model / "config.json").read_bytes()).hexdigest()), indent=2) + "\n")
torch.distributed.destroy_process_group()
