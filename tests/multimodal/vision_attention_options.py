"""Focused pinned VisionAttention option differential on one claimed GPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def reference(root):
    source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
    hashes = {}
    for relative in ["layers/attention/vision.py", "layers/layernorm.py", "layers/linear.py"]:
        path = "python/sglang/srt/" + relative
        contents = (source / path).read_bytes()
        assert contents == subprocess.check_output(["git", "-C", str(source), "show", f"{PIN}:{path}"])
        hashes[path] = hashlib.sha256(contents).hexdigest()
    sys.path.insert(0, str(source / "python"))
    import torch
    from safetensors.torch import save_file
    from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
    from sglang.srt.layers.attention.vision import VisionAttention, prepare_vision_attention_metadata
    from sglang.srt.layers.dp_attention import initialize_dp_attention
    from sglang.srt.runtime_context import get_parallel, publish
    from sglang.srt.server_args import prepare_server_args

    torch.cuda.set_device(0)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(8)
    args = prepare_server_args(["--model-path", os.environ["QVAC_GRID_TEST_QWEN3_5_MODEL"],
        "--tp-size", "1", "--enforce-disable-flashinfer-allreduce-fusion"])
    args.resolve_once(); publish(args, role="scheduler")
    get_parallel().override_permanently(tp_rank=0, attn_tp_rank=0, attn_cp_size=1)
    init_distributed_environment(world_size=1, rank=0, local_rank=0)
    initialize_model_parallel(); initialize_dp_attention(args)
    specs = [(True, True, False, 64, 4, 1e-6), (False, False, False, 64, 4, 1e-6),
             (False, True, True, 80, 4, 1e-6), (True, True, True, 64, 2, 1e-6),
             (True, False, True, 80, 2, 1e-3)]
    cases = []
    with torch.inference_mode(), torch.device("cuda"):
        for i, (qb, pb, norm, dim, kv, eps) in enumerate(specs):
            c = dict(name=f"case{i}", embed=128, heads=4, kv_heads=kv, head_dim=dim,
                     qkv_bias=qb, proj_bias=pb, norm=norm, eps=eps)
            layer = VisionAttention(c["embed"], c["heads"], c["heads"] * dim, True,
                num_kv_heads=kv, head_dim=dim, qkv_backend="fa3", qkv_bias=qb,
                proj_bias=pb, qk_normalization_by_head_size=norm, layer_norm_eps=eps)
            tensors = {}
            torch.manual_seed(1234 + i)
            for n, p in layer.named_parameters():
                p.copy_(torch.randn_like(p) * (0.3 if "norm" in n else 0.05))
                tensors["attn." + n] = p.detach().cpu().contiguous()
            x = torch.randn(1, 17, c["embed"], dtype=torch.bfloat16)
            angles = torch.randn(17, dim // 2, dtype=torch.float32)
            cos, sin = angles.cos(), angles.sin()
            cu = torch.tensor([0, 5, 17], dtype=torch.int32)
            meta = prepare_vision_attention_metadata(cu, torch.device("cuda"))
            y = layer(x, cu_seqlens=cu, rotary_pos_emb_cos=cos, rotary_pos_emb_sin=sin,
                      forward_metadata=meta)
            for n, value in dict(input=x, cos=cos, sin=sin, output=y).items():
                tensors[n] = value.detach().cpu().contiguous()
            directory = root / c["name"]; directory.mkdir(exist_ok=True)
            save_file(tensors, str(directory / "model.safetensors"))
            (directory / "model.safetensors.index.json").write_text(json.dumps(
                dict(weight_map={n: "model.safetensors" for n in tensors})) + "\n")
            cases.append(c)
    (root / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    (root / "reference.json").write_text(json.dumps(dict(pin=PIN, source_sha256=hashes,
        backend="fa3", torch=torch.__version__, cases=len(cases)), indent=2) + "\n")
    torch.distributed.destroy_process_group()


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(str(Path(venv) / "bin/python"), [str(Path(venv) / "bin/python"), *sys.argv])
    if sys.argv[1] == "--reference":
        reference(Path(sys.argv[2])); return
    import torch
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: claimed GPU required"); return
    root = Path(os.environ.get("QVAC_GRID_MM_EVIDENCE_DIR", os.environ["TMPDIR"])) / "attention-options"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "reference.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1",
            __file__, "--reference", str(root)], check=True, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    subprocess.run([sys.argv[1], "--gpu", str(root), os.environ["QVAC_GRID_TEST_QWEN3_5_MANIFEST"]],
                   check=True, timeout=600)


if __name__ == "__main__":
    main()
