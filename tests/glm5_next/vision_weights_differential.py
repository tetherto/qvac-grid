"""Complete vision residency/storage against SGLang's constructor and loader.

CPU only; no server or reference launch and no multimodal forward.
"""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

sys.dont_write_bytecode = True
venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
    interpreter = Path(venv) / "bin/python"
    if not interpreter.is_file():
        print("QVAC_GRID_TEST_SKIPPED: pinned upstream interpreter missing")
        raise SystemExit(0)
    os.execv(str(interpreter), [str(interpreter), *sys.argv])
binary, model = sys.argv[1], Path(sys.argv[2])
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
pin = SGLANG_COMMIT
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
files = ["python/sglang/srt/models/glm5_next.py", "python/sglang/srt/models/glm4v.py",
         "python/sglang/srt/models/glm_ocr.py", "python/sglang/srt/layers/attention/vision.py",
         "python/sglang/srt/layers/attention/vision_utils.py",
         "python/sglang/srt/layers/linear.py", "python/sglang/srt/layers/conv.py",
         "python/sglang/srt/layers/layernorm.py"]
for name in files:
    assert (source / name).read_bytes() == subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:{name}"])
# CPU platform, as tests/multimodal/vision_differential.py selects it.
os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
sys.path.insert(0, str(source / "python"))
import torch
from safetensors import safe_open
from sglang.srt.configs.glm5_next import Glm5NextConfig
from sglang.srt.layers import linear as L
from sglang.srt.layers.attention.vision_utils import update_vit_attn_dummy_heads_config
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration, Glm5NextVisionModel
from sglang.srt.runtime_context import get_parallel, override_platform, publish, reset_context
from sglang.srt.server_args import prepare_server_args

torch.set_default_dtype(torch.bfloat16)
torch.set_num_threads(8)
root = json.loads((model / "config.json").read_text())
config = Glm5NextConfig(**root)
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
quant = ModelOptFp4Config.from_config(root["quantization_config"])
quant.packed_modules_mapping = Glm5NextForConditionalGeneration.packed_modules_mapping
count = 0
with torch.inference_mode():
    for tp, rank in [(4, i) for i in range(4)] + [(1, 0), (2, 1)]:
        reset_context()
        # Resolving a DSA model needs a CUDA host: the DSA arm of
        # _handle_model_specific_adjustments probes
        # torch.cuda.get_device_capability() and the default mamba extra_buffer
        # requires a CUDA platform. Resolution alone therefore sees an SM90
        # CUDA host, emulated with override_platform plus a patched capability;
        # the device stays cpu, and constructor and loader run on the
        # unemulated CPU platform.
        with override_platform(is_cuda=True), patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            args = prepare_server_args(["--model-path", str(model), "--tp-size", str(tp), "--device", "cpu"])
            args.resolve_once()
        publish(args, role="scheduler")
        get_parallel().override_permanently(tp_rank=rank, attn_tp_rank=rank,
            moe_tp_rank=rank, tp_group=None, attn_cp_size=1)
        L._resolve_linear_group = lambda *a, **kw: L._LogicalGroup(rank, tp)
        update_vit_attn_dummy_heads_config(config)
        visual = Glm5NextVisionModel(config.vision_config, quant, prefix="visual")
        # The original target loader operates on a visual-only module graph;
        # its real padding, namespace mapping and stacked loaders run unchanged.
        target = torch.nn.Module()
        target.visual = visual
        target.config = config.text_config
        target.mm_config = config
        target.quant_config = quant
        target.num_fused_shared_experts = 0
        target.fuse_qkv_a_proj = False
        target.encoder_only = True
        target.language_only = False
        def sources():
            for name in sorted(index):
                if name.startswith("model.visual."):
                    with safe_open(model / index[name], framework="pt", device="cpu") as f:
                        yield name, f.get_tensor(name)
        Glm5NextForConditionalGeneration.load_weights(target, sources())
        expected = {}
        for name, p in target.named_parameters():
            data = p.detach().contiguous().view(torch.uint8).numpy()
            expected[name] = (p.numel() * p.element_size(), hashlib.sha256(data).hexdigest(),
                "BFloat16" if p.dtype == torch.bfloat16 else "Float" if p.dtype == torch.float32 else str(p.dtype),
                tuple(p.shape))
        lines = subprocess.check_output([binary, str(model), str(tp), str(rank)], text=True).splitlines()
        actual = {p[0]: (int(p[1]), p[2], p[3], tuple(map(int, p[4:]))) for p in map(str.split, lines)}
        assert actual == expected, (tp, rank, sorted(set(actual) ^ set(expected)),
            [name for name in actual.keys() & expected.keys() if actual[name] != expected[name]])
        count += len(expected)
        print(f"PASS TP{tp} rank {rank}: {len(expected)} vision parameters, {sum(v[0] for v in actual.values())} bytes", flush=True)
        del visual, target, expected, actual
        gc.collect()
print(f"PASS {count} complete vision storage/shape/byte/hash checks against {pin}")
