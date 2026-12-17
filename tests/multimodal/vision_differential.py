"""SGLang Qwen3VL constructor/loader differential; all artifacts live in TMPDIR.

CPU storage qualification never executes the CPU attention fallback. GPU
component qualification uses the real reference FA3 encoder (separate test).
"""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        python = str(Path(venv) / "bin/python")
        os.execv(python, [python, *sys.argv])
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    model = os.environ.get("QVAC_GRID_TEST_QWEN3_5_MODEL")
    if not source or not model or not Path(model, "config.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: pinned upstream source and Qwen checkpoint required")
        return
    source, model = Path(source), Path(model)
    os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
    files = ["models/qwen3_vl.py", "layers/attention/vision.py", "layers/linear.py",
             "layers/conv.py", "layers/vocab_parallel_embedding.py"]
    hashes = {}
    for relative in files:
        path = "python/sglang/srt/" + relative
        pinned = subprocess.check_output(["git", "-C", str(source), "show", f"{PIN}:{path}"])
        assert (source / path).read_bytes() == pinned, f"unverified upstream source: {path}"
        hashes[path] = hashlib.sha256(pinned).hexdigest()
    sys.path.insert(0, str(source / "python"))
    import torch
    from safetensors import safe_open
    from sglang.srt.configs.qwen3_vl import Qwen3VLVisionConfig
    from sglang.srt.distributed.parallel_state import init_model_parallel_group
    from sglang.srt.layers import linear as L
    from sglang.srt.model_loader.weight_utils import default_weight_loader
    from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel
    from sglang.srt.runtime_context import get_parallel, publish, reset_context
    from sglang.srt.server_args import prepare_server_args

    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(8)
    cfg = json.loads((model / "config.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    summaries = []
    # A real one-rank Gloo PP group supplies the constructor's PP ownership.
    # TP stays a logical partition because this test never executes forward.
    torch.distributed.init_process_group("gloo", store=torch.distributed.HashStore(), rank=0, world_size=1)
    pp_group = None
    for tp, rank in [(1, 0), (2, 0), (2, 1)]:
        reset_context()
        args = prepare_server_args(["--model-path", str(model), "--tp-size", str(tp), "--device", "cpu",
            "--mamba-radix-cache-strategy", "no_buffer", "--disable-overlap-schedule"])
        args.resolve_once(); publish(args, role="scheduler")
        if pp_group is None:
            pp_group = init_model_parallel_group([[0]], 0, "gloo", use_pynccl=False,
                use_custom_allreduce=False, use_mscclpp=False, use_torch_symm_mem_allreduce=False,
                group_name="vision-residency-pp")
        get_parallel().override_permanently(tp_rank=rank, attn_tp_rank=rank,
            tp_group=None, pp_group=pp_group, attn_cp_size=1)
        # The reference logical partition group: no GPU/communicator needed
        # for constructor and loader checks (same approach as GLM residency).
        L._resolve_linear_group = lambda *a, **kw: L._LogicalGroup(rank, tp)
        with torch.inference_mode():
            tower = Qwen3VLMoeVisionModel(Qwen3VLVisionConfig(**cfg["vision_config"]))
            params = dict(tower.named_parameters())
            for original in sorted(index):
                name = original.removeprefix("model.")
                if not name.startswith("visual."):
                    continue
                name = name.removeprefix("visual.").replace("attn.qkv.", "attn.qkv_proj.")
                parameter = params[name]
                loader = getattr(parameter, "weight_loader", default_weight_loader)
                with safe_open(model / index[original], framework="pt", device="cpu") as f:
                    loader(parameter, f.get_tensor(original))
            expected = {}
            for name, p in params.items():
                data = p.detach().contiguous().view(torch.uint8).numpy()
                expected["visual." + name] = (p.numel() * p.element_size(),
                    hashlib.sha256(data).hexdigest(), "BFloat16", tuple(p.shape))
            lines = subprocess.check_output([sys.argv[1], "--weights", str(model), str(tp), str(rank)], text=True).splitlines()
            actual = {p[0]: (int(p[1]), p[2], p[3], tuple(map(int, p[4:]))) for p in map(str.split, lines)}
            assert actual == expected, (tp, rank, sorted(set(actual) ^ set(expected)),
                [n for n in actual.keys() & expected.keys() if actual[n] != expected[n]])
            summaries.append(dict(tp=tp, rank=rank, parameters=len(actual), bytes=sum(x[0] for x in actual.values())))
            print(f"PASS TP{tp} rank {rank}: {len(actual)} exact parameter shapes/bytes/hashes", flush=True)
        del tower, params, expected, actual
        gc.collect()
    pp_group.destroy()
    torch.distributed.destroy_process_group()
    out = Path(os.environ.get("QVAC_GRID_MM_EVIDENCE_DIR", os.environ["TMPDIR"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "vision-residency.json").write_text(json.dumps(dict(pin=PIN, checkpoint=str(model),
        config_sha256=hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
        source_sha256=hashes, torch=torch.__version__, results=summaries), indent=2) + "\n")


if __name__ == "__main__":
    main()
