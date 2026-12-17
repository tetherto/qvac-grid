"""Pinned V4.1 image recipe, typed warmup and processor identity; CPU only."""
import ast
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

model = Path(os.environ.get("QVAC_GRID_TEST_DEEPSEEK_V41_MODEL", ""))
source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
corpus = Path(os.environ.get("QVAC_GRID_TEST_DEEPSEEK_V41_IMAGE_CORPUS", ""))
if not (model / "config.json").is_file() or not (source / "python").is_dir() or not (corpus / "image-0.png").is_file():
    print("QVAC_GRID_TEST_SKIPPED: provide original V4.1 checkpoint/pin/image corpus")
    raise SystemExit(77)
pin = SGLANG_COMMIT
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
sys.path.insert(0, str(source / "python"))
import transformers
from transformers import AutoTokenizer
from tokenizers import Tokenizer
from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe
from types import SimpleNamespace
from unittest.mock import patch
from sglang.srt.configs.deepseek_v41 import normalize_deepseek_v41_config
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.multimodal.cache.identity import build_processor_fingerprint
assert transformers.__version__ == "5.19.0"
tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
recipe = DeepSeekRecipe("dsv41", tokenizer)
uris = ["data:image/png;base64," + base64.b64encode((corpus / f"image-{i}.png").read_bytes()).decode() for i in range(2)]
images = [dict(type="image_url", image_url=dict(url=uri)) for uri in uris]
contents = [[images[0]], [dict(type="text", text="before"), images[0], dict(type="text", text="after")],
            [images[0], images[1]], [images[1], dict(type="text", text="between"), images[0]]]
checks = 0
for content in contents:
    for thinking in [False, True]:
        for effort in [None, "low"]:
            expected_body = dict(messages=[dict(role="user", content=content)], thinking=thinking)
            native_body = dict(messages=expected_body["messages"], chat_template_kwargs=dict(thinking=thinking))
            if effort is not None:
                expected_body["reasoning_effort"] = native_body["reasoning_effort"] = effort
            expected = recipe.encode(expected_body)
            actual = json.loads(subprocess.check_output([sys.argv[1], str(model)], input=json.dumps(native_body), text=True))
            assert actual["ids"] == expected, (native_body, actual, expected)
            checks += 1

raw = subprocess.check_output(["git", "-C", str(source), "show", pin + ":python/sglang/srt/entrypoints/http_server.py"], text=True)
minimum = next(ast.literal_eval(node.value) for node in ast.parse(raw).body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "MINIMUM_PNG_PICTURE_BASE64" for target in node.targets))
uri = "data:image/png;base64," + minimum
body = dict(messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url=uri)),
                    dict(type="text", text="Describe the image.")])], thinking=False)
actual = json.loads(subprocess.check_output([sys.argv[1], str(model)], input=json.dumps(dict(warmup=True)), text=True))
assert actual == dict(ids=recipe.encode(body), images=[uri]), actual
legacy = json.loads(subprocess.check_output([sys.argv[1], str(model)], input=json.dumps(dict(warmup=False)), text=True))
assert not legacy["images"] and legacy["ids"], legacy

# Native fingerprints the checkpoint's config.json, normalized as
# DeepseekV41Config.__init__ normalizes its kwargs, as the Qwen and GLM
# differentials feed their raw config.json.
config = normalize_deepseek_v41_config(json.loads((model / "config.json").read_text()))
hf_config = SimpleNamespace(to_dict=lambda: config)
hf_tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
for settings, backend, disabled in [(None, "auto", False), ({}, "pil", False),
                                    (dict(image=dict(detail="high"), unknown=[True, 1, 1.0]), "auto", True)]:
    # Exercise the real pinned identity/payload methods without initializing an
    # accelerator/server. The genuine AUTO constructor payload is independently
    # captured with the serving reference and resolves to this CPU backend.
    processor = DeepseekV41ImageProcessor.__new__(DeepseekV41ImageProcessor)
    processor._processor = hf_tokenizer
    processor.preprocess_backend = "cpu"
    processor.image_processor_backend = backend
    processor._feature_transport = SimpleNamespace(mm_feature_transport="cpu")
    processor.image_config = (settings or {}).get("image", {})
    processor.video_config = processor.audio_config = {}
    context = SimpleNamespace(disable_fast_image_processor=disabled, mm_process_config=settings)
    with patch("sglang.srt.multimodal.cache.identity.get_mm", return_value=context), \
            patch("sglang.srt.multimodal.cache.identity.get_model", return_value=SimpleNamespace(revision=None)):
        expected = build_processor_fingerprint(processor, hf_config)
        actual = json.loads(subprocess.check_output([sys.argv[2], "--fingerprint"],
            input=json.dumps(dict(config=settings, backend=backend, disable_fast=disabled)), text=True))
        assert actual == expected, (settings, backend, actual, expected)
print(f"PASS {checks} pinned image recipe cases, real typed/legacy warmup and 3 processor identities")
