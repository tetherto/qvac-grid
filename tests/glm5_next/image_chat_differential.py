"""GLM image template ordering and token IDs against the actual HF template."""
import itertools
import ast
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import struct
from enum import Enum
from collections.abc import Mapping
from types import SimpleNamespace
import numpy as np
import torch
import transformers

model = Path(os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_MODEL", ""))
if not (model / "chat_template.jinja").is_file():
    print("QVAC_GRID_TEST_SKIPPED: provide GLM checkpoint")
    raise SystemExit(77)
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

template = _compile_jinja_template((model / "chat_template.jinja").read_text())
tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
parts = [
    "ordinary text",
    [{"type": "image", "image": "opaque"}],
    [{"type": "text", "text": "before"}, {"type": "image_url", "image_url": {"url": "opaque"}},
     {"type": "text", "text": "between"}, {"type": "image", "image": "other"}, "after"],
    [{"type": "image", "image": "first"}, {"type": "image", "image": "second"}],
]
count = 0
for content, effort, clear in itertools.product(parts, ["low", "high", "max"], [False, True]):
    messages = [{"role": "system", "content": "system"},
                {"role": "user", "content": content}]
    body = dict(messages=messages, chat_template_kwargs=dict(reasoning_effort=effort, clear_thinking=clear))
    expected = template.render(messages=messages, reasoning_effort=effort,
                               clear_thinking=clear, add_generation_prompt=True)
    actual = json.loads(subprocess.check_output([sys.argv[1], str(model), "--template-ids"],
                       input=json.dumps(body), text=True))
    assert actual == [expected, tokenizer.encode(expected, add_special_tokens=False).ids, ""], (body, actual, expected)
    # Bare strings inside a parts list belong to the raw checkpoint corpus,
    # outside OpenAI's typed content-part schema. Exercise HTTP for typed inputs.
    if not isinstance(content, list) or all(isinstance(part, dict) for part in content):
        http = json.loads(subprocess.check_output([sys.argv[1], str(model)],
                          input=json.dumps(body), text=True))
        assert http == actual, (body, http, actual)
    count += 1
print(f"PASS {count} GLM image template/token-ID/order cases")

source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
pin = SGLANG_COMMIT
assert transformers.__version__ == "5.19.0"

def extract(path, names, namespace, owner=None):
    raw = subprocess.check_output(["git", "-C", str(source), "show", pin + ":python/sglang/srt/" + path])
    nodes = ast.parse(raw).body
    if owner:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner).body
    nodes = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    for node in nodes:
        node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), path, "exec"), namespace)

class Provider:
    pass

ns = dict(torch=torch, np=np, dataclasses=dataclasses, Enum=Enum, Path=Path,
          Mapping=Mapping,
          struct=struct, json=json, hashlib=hashlib, CONTENT_HASH_PREFIX="sha256:",
          transformers=transformers, PreprocessFingerprintProvider=Provider,
          get_model=lambda: SimpleNamespace(revision=None))
extract("multimodal/cache/identity.py", {"_canonicalize", "_canonical_sort_key", "_qualified_type_name",
        "_canonical_json", "_digest_bytes", "build_processor_fingerprint"}, ns)
extract("multimodal/processors/base_processor.py", {"preprocess_fingerprint_payload"}, ns, "BaseMultimodalProcessor")
Wrapper = type("Glm5NextProcessor", (), dict(__module__="transformers.models.glm5_next.processing_glm5_next"))
Processor = type("Glm4vImageProcessor", (Provider,), dict(__module__="sglang.srt.multimodal.processors.glm4v"))
config = json.loads((model / "config.json").read_text())
for settings in [None, {}, dict(image=dict(max_image_tokens=128), unknown=[True, 1, 1.0])]:
    processor = Processor()
    processor._processor = Wrapper()
    processor.gpu_image_decode = True
    processor.image_processor_backend = "auto"
    processor._feature_transport = SimpleNamespace(mm_feature_transport="cpu")
    processor.image_config = (settings or {}).get("image", {})
    processor.video_config = processor.audio_config = {}
    processor.preprocess_fingerprint_payload = lambda: ns["preprocess_fingerprint_payload"](processor)
    ns["get_mm"] = lambda: SimpleNamespace(disable_fast_image_processor=False, mm_process_config=settings)
    expected = ns["build_processor_fingerprint"](processor, SimpleNamespace(to_dict=lambda: config))
    actual = json.loads(subprocess.check_output([sys.argv[1], str(model)],
                       input=json.dumps(dict(processor_fingerprint=settings)), text=True))
    assert actual == expected, (settings, actual, expected)
print("PASS 3 GLM processor fingerprints against pinned identity/payload methods")

# Typed startup media is unexpanded here; shared startup performs the normal
# processor/encoder/merge path. Preserve the existing text-only NEXTN prefix.
http_raw = subprocess.check_output(["git", "-C", str(source), "show",
    pin + ":python/sglang/srt/entrypoints/http_server.py"], text=True)
minimum = next(ast.literal_eval(node.value) for node in ast.parse(http_raw).body
    if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and
    target.id == "MINIMUM_PNG_PICTURE_BASE64" for target in node.targets))
uri = "data:image/png;base64," + minimum
messages = [dict(role="user", content=[dict(type="image_url", image_url=dict(url=uri)),
                                       dict(type="text", text="Describe the image.")])]
prompt = template.render(messages=messages, add_generation_prompt=True)
for enabled in [False, True]:
    actual = json.loads(subprocess.check_output([sys.argv[1], str(model)],
        input=json.dumps(dict(server_warmup=enabled)), text=True))
    expected = dict(input_ids=tokenizer.encode(prompt if enabled else
        "The capital city of France is", add_special_tokens=False).ids,
        images=[uri] if enabled else [])
    assert actual == expected, (enabled, actual, expected)
print("PASS pinned typed GLM image warmup and legacy text/NEXTN envelope")
