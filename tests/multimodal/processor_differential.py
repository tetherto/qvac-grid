"""CPU replay against immutable SGLang methods and its Transformers processor.

No reference math is reimplemented: AST extraction avoids importing the
reference's GPU serving stack. Corpus/results stay in TMPDIR or
QVAC_GRID_MM_EVIDENCE_DIR.
"""
import ast
import dataclasses
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, List, Mapping, Optional
from enum import Enum
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    venv=os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve()!=Path(venv).resolve():
        interpreter=Path(venv)/"bin/python"
        if not interpreter.is_file():
            print("QVAC_GRID_TEST_SKIPPED: upstream interpreter missing");return
        os.execv(str(interpreter),[str(interpreter),*sys.argv])
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    model = os.environ.get("QVAC_GRID_TEST_QWEN3_5_MODEL")
    if not source or not model or not Path(source).is_dir() or not Path(model, "preprocessor_config.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: upstream source and Qwen processor checkpoint required")
        return
    try:
        import numpy as np
        import torch
        import transformers
        from PIL import Image
        from transformers import AutoTokenizer
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: pinned Transformers, Torch and Pillow required")
        return
    if transformers.__version__ != "5.19.0":
        raise RuntimeError("processor differential requires pinned Transformers 5.19.0")
    hashes = {}
    # The item, modality and digest classes are imported from the checkout:
    # refuse a moving or locally modified tree instead of testing it.
    head = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    assert head == PIN, (head, PIN)
    subprocess.check_call(["git", "-C", source, "diff", "--quiet", PIN, "--", "python/sglang"])
    sys.path.insert(0, str(Path(source)/"python"))
    from sglang.srt.managers.req_types import MultimodalDataItem
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.cache.digest import dataclass_items
    from sglang.srt.multimodal.cache.identity import resolve_multimodal_item_hash as resolve_artifact_hash


    def extract(relative, names, namespace, class_name=None):
        path = "python/sglang/srt/" + relative
        raw = subprocess.check_output(["git", "-C", source, "show", f"{PIN}:{path}"])
        hashes[path] = hashlib.sha256(raw).hexdigest()
        nodes = ast.parse(raw).body
        if class_name:
            nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name).body
        nodes = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
        assert len(nodes) == len(names), (relative, names)
        for node in nodes:
            node.decorator_list = []
        exec(compile(ast.fix_missing_locations(ast.Module(body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *nodes], type_ignores=[])), path, "exec"), namespace)

    ns = dict(torch=torch, np=np, Any=Any, Mapping=Mapping, Optional=Optional,
              dataclasses=dataclasses, Enum=Enum, Path=Path, struct=struct,
              json=json, hashlib=hashlib, CONTENT_HASH_PREFIX="sha256:", _SHA256_HEX_LENGTH=64,
              dataclass_items=dataclass_items)
    extract("multimodal/cache/identity.py", {
        "_canonicalize", "_canonical_sort_key", "_qualified_type_name", "_canonical_json",
        "_digest_bytes", "_hash_parts", "parse_content_hash", "build_artifact_key",
        "resolve_multimodal_item_hash", "build_processor_fingerprint"}, ns)
    pads = dict(hashlib=hashlib, _MM_WIDE_PAD_TAG=b"sglang-mm-wide-pad-v1",
                _MM_WIDE_PAD_MASK=(1 << 62)-1, _MM_IDENTITY_BYTES=32, MM_PAD_SHIFT_VALUE=1000000)
    extract("managers/req_types.py", {"_compute_pad_values"}, pads)
    modality = SimpleNamespace(IMAGE="image", VIDEO="video", AUDIO="audio")
    mm = dict(torch=torch, List=List, Modality=modality)
    extract("multimodal/processors/base_processor.py", {"build_input_ids"}, mm, "BaseMultimodalProcessor")
    extract("multimodal/processors/qwen_vl.py", {
        "_as_grid_batch", "_compute_image_only_mrope_positions_from_offsets"}, mm, "QwenVLImageProcessor")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    processor = Qwen2VLImageProcessor.from_pretrained(model, local_files_only=True)
    cfg = json.loads(Path(model, "config.json").read_text())
    fake = SimpleNamespace(IM_TOKEN_ID=cfg["image_token_id"], spatial_merge_size=processor.merge_size,
        _spatial_merge_size=processor.merge_size, model_type=cfg["model_type"], _tokenizer=tokenizer,
        _as_grid_batch=mm["_as_grid_batch"])
    root = os.environ.get("QVAC_GRID_MM_EVIDENCE_DIR")
    temporary = None
    if root:
        directory = Path(root)
        directory.mkdir(parents=True, exist_ok=True)
    else:
        temporary = tempfile.TemporaryDirectory(prefix="mm-diff-", dir=os.environ["TMPDIR"])
        directory = Path(temporary.name)
    rng = np.random.default_rng(175)
    files, pil_images, media_hashes = [], [], {}
    for index, (width, height, mode, fmt) in enumerate([
        (31,47,"RGB","PNG"), (257,193,"RGB","PNG"), (193,257,"RGBA","PNG"),
        (129,121,"L","PNG"), (240,144,"P","PNG"), (63,65,"I;16","PNG"),
        (256,256,"RGB","PNG"), (513,769,"RGB","PNG"), (777,333,"RGB","JPEG"),
        (321,99,"L","JPEG"), (245,243,"CMYK","JPEG"), (1024,32,"RGB","PNG")]):
        channels = {"RGB":3,"RGBA":4,"L":1,"P":1,"I;16":1,"CMYK":4}[mode]
        shape = (height,width,channels) if channels>1 else (height,width)
        data = rng.integers(0,65536 if mode=="I;16" else 256,shape,dtype=np.uint16 if mode=="I;16" else np.uint8)
        image = Image.fromarray(data) if mode not in ("P","CMYK") else Image.frombytes(mode,(width,height),data.tobytes())
        if mode=="P":
            image.putpalette(rng.integers(0,256,768,dtype=np.uint8).tolist())
            image.info["transparency"] = 0
        path = directory / f"image-{index}.{'jpg' if fmt=='JPEG' else 'png'}"
        image.save(path, format=fmt)
        files.append(str(path))
        with Image.open(path) as saved:
            saved.load()
            pil_images.append(saved.convert("RGB"))
        media_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    cases, expected, names = [], [], []
    feature_items = {}

    def add(name, indices, kwargs=None):
        kwargs = kwargs or {}
        text = "Compare " + " and ".join("<|vision_start|><|image_pad|><|vision_end|>" for _ in indices) + " carefully."
        ids = tokenizer.encode(text)
        raw = processor(images=[pil_images[i] for i in indices], return_tensors="pt", **kwargs)
        effective_merge = kwargs.get("merge_size", processor.merge_size)
        fake.spatial_merge_size = fake._spatial_merge_size = effective_merge
        expanded, offsets, modalities = mm["build_input_ids"](fake, ids, raw.image_grid_thw)
        expanded = list(map(int, expanded))
        items, native_items, padded = [], [], list(expanded)
        start = 0
        tensors = []
        for grid, offset in zip(raw.image_grid_thw, offsets):
            count = int(grid.prod())
            feature = raw.pixel_values[start:start+count].contiguous()
            feature_digest = hashlib.sha256(feature.view(torch.uint8).numpy().tobytes()).hexdigest()
            feature_hash = int.from_bytes(bytes.fromhex(feature_digest)[:8], "big")
            item = MultimodalDataItem(modality=Modality.IMAGE, feature=feature)
            item.model_specific_data["image_grid_thw"] = grid.unsqueeze(0).contiguous()
            item.set_pad_value()
            feature_hash, values = item.hash, list(item.pad_values)
            tensors.append(item)
            a,b = map(int,offset)
            padded[a:b+1] = [values[i%4] for i in range(b-a+1)]
            items.append(dict(hash=feature_hash, pad_values=values, feature_sha256=feature_digest,
                shape=list(feature.shape), grid=grid.tolist(), offsets=[[a,b]]))
            native_items.append(SimpleNamespace(is_image=lambda:True,offsets=[(a,b)],
                model_specific_data={"image_grid_thw":grid.unsqueeze(0)}))
            start += count
        positions, delta = mm["_compute_image_only_mrope_positions_from_offsets"](
            fake,len(expanded),native_items,torch.int64,torch.device("cpu"))
        cases.append(dict(prompt=text,images=[files[i] for i in indices],kwargs=kwargs))
        expected.append(dict(input_ids=expanded,padded_input_ids=padded,
            mrope_positions=positions.flatten().tolist(),mrope_position_delta=int(delta),items=items))
        names.append(name)
        feature_items[id(expected[-1])] = tensors

    for i in range(len(files)):
        add(f"codec-{i}",[i])
    add("multiple",[0,1,0])
    add("reordered",[1,0])
    for kwargs in [{"min_pixels":4096,"max_pixels":16384}, {"size":{"shortest_edge":4096,"longest_edge":16384}},
                   {"do_normalize":False}, {"do_rescale":False}, {"image_mean":[0.1,0.2,0.3],"image_std":[0.4,0.5,0.6]},
                   {"resample":2}, {"resample":0}, {"merge_size":1,"temporal_patch_size":3}]:
        add("kwargs-"+str(kwargs),[1,0],kwargs)
    add("single-token-image", [0], {"min_pixels":1024,"max_pixels":1024})
    # Identity uses the reference's typed canonicalization and namespace helper;
    # the namespaced value is its full-width artifact fingerprint.
    for kwargs in [{}, {"image":{"size":{"longest_edge":65536}},"new_option":[True,1,1.0,None,-0.0]},
                   {"é🙂":"值","z":False,"a":0.000001}]:
        digest="sha256:"+"0123456789abcdef"*4
        fingerprint="sha256:"+"fedcba9876543210"*4
        for h in [0,255,256,2**63+11,2**64-1]:
            key=ns["build_artifact_key"](digest,modality="image",processor_fingerprint=fingerprint,preprocess_kwargs=kwargs)
            names.append("identity")
            cases.append(dict(op="identity",digest=digest,fingerprint=fingerprint,hash=str(h),kwargs=kwargs))
            expected.append(dict(canonical=ns["_canonical_json"](kwargs).decode(),key=key,
                namespaced=resolve_artifact_hash(existing_hash=h,namespace=key),
                pad_values=pads["_compute_pad_values"](h.to_bytes(8,"big"))))
    image_part=dict(type="image_url",image_url=dict(url="data:image/png;base64,unused"))
    for messages in [[dict(role="user",content=[dict(type="text",text="Describe."),image_part])],
                     [dict(role="system",content="Be concise."),
                      dict(role="user",content=[image_part,dict(type="text",text="Compare."),image_part])]]:
        for thinking in (False,True):
            text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                enable_thinking=thinking,reasoning_effort="xhigh")
            cases.append(dict(op="chat",messages=messages,
                chat_template_kwargs=dict(enable_thinking=thinking,reasoning_effort="xhigh")))
            names.append("chat-image-template")
            expected.append(dict(text=text,ids=tokenizer.encode(text)))
    class Provider:pass
    ns.update(PreprocessFingerprintProvider=Provider,transformers=transformers,
        get_model=lambda:SimpleNamespace(revision=None))
    extract("multimodal/processors/base_processor.py",{"preprocess_fingerprint_payload"},ns,"BaseMultimodalProcessor")
    Wrapper=type("Qwen3VLProcessor",(),dict(__module__="transformers.models.qwen3_vl.processing_qwen3_vl"))
    Processor=type("QwenVLImageProcessor",(Provider,),dict(__module__="sglang.srt.multimodal.processors.qwen_vl"))
    for settings in [None,{},dict(image=dict(size=dict(longest_edge=65536)),unknown=[True,1,1.0])]:
        effective=settings or {}
        upstream=Processor()
        upstream._processor=Wrapper();upstream.gpu_image_decode=True
        upstream.image_processor_backend="auto";upstream.mm_feature_transport="cpu"
        upstream._feature_transport=SimpleNamespace(mm_feature_transport="cpu")
        upstream.image_config=effective.get("image",{});upstream.video_config={};upstream.audio_config={}
        upstream.preprocess_fingerprint_payload=lambda:ns["preprocess_fingerprint_payload"](upstream)
        ns["get_mm"]=lambda:SimpleNamespace(disable_fast_image_processor=False,mm_process_config=settings)
        fingerprint=ns["build_processor_fingerprint"](upstream,SimpleNamespace(to_dict=lambda:cfg))
        cases.append(dict(op="fingerprint",config=settings));names.append("processor-fingerprint")
        expected.append(dict(fingerprint=fingerprint))
    # Exercise the serving factory, native IO/processor executors, artifact
    # retention and prompt recomposition against the reference's cached
    # identities.
    for case, reference in list(zip(cases,expected)):
        if "images" not in case:
            continue
        settings={"image":case["kwargs"]}
        upstream=Processor();upstream._processor=Wrapper();upstream.gpu_image_decode=True
        upstream.image_processor_backend="auto";upstream.mm_feature_transport="cpu"
        upstream._feature_transport=SimpleNamespace(mm_feature_transport="cpu")
        upstream.image_config=settings.get("image",{});upstream.video_config={};upstream.audio_config={}
        upstream.preprocess_fingerprint_payload=lambda:ns["preprocess_fingerprint_payload"](upstream)
        ns["get_mm"]=lambda:SimpleNamespace(disable_fast_image_processor=False,mm_process_config=settings)
        fingerprint=ns["build_processor_fingerprint"](upstream,SimpleNamespace(to_dict=lambda:cfg))
        tensors = feature_items.get(id(reference), [])
        reference=deepcopy(reference)
        uncached_reference=deepcopy(reference)
        for index,(item,path) in enumerate(zip(reference["items"],case["images"])):
            def update(output, scoped):
                entry=output["items"][index]
                entry["hash"]=scoped.hash;entry["pad_values"]=list(scoped.pad_values)
                a,b=entry["offsets"][0]
                output["padded_input_ids"][a:b+1]=[entry["pad_values"][i%4] for i in range(b-a+1)]
            # Qwen3.5 without retention uses BaseProcessor's scoped input.
            scoped=deepcopy(tensors[index]);scoped.clear_identity()
            scoped.bind_processor_fingerprint(fingerprint);scoped.set_pad_value()
            update(uncached_reference,scoped)
            # Qwen's cached producer hashes (feature, grid), then the common
            # frontend wraps that full artifact identity in processor scope.
            digest=ns["_digest_bytes"](Path(path).read_bytes())
            key=ns["build_artifact_key"](digest,modality="image",processor_fingerprint=fingerprint,preprocess_kwargs={})
            source_item=tensors[index]
            h=resolve_artifact_hash(feature=(source_item.feature,source_item.model_specific_data["image_grid_thw"].reshape(3)),namespace=key)
            scoped=deepcopy(source_item);scoped.clear_identity()
            scoped.set_identity(h.to_bytes(32,"big"));scoped.bind_processor_fingerprint(fingerprint)
            update(reference,scoped)
        cases.append(dict(case,op="pipeline"));expected.append(reference);names.append("serving-artifact-pipeline")
        cases.append(dict(case,op="pipeline",cache_mb=0));expected.append(uncached_reference);names.append("serving-no-retention-scope")
    output = subprocess.check_output([sys.argv[1],model],text=True,input="".join(json.dumps(case)+"\n" for case in cases))
    actual = [json.loads(line) for line in output.splitlines()]
    assert len(actual)==len(expected),(len(actual),len(expected))
    failures=[]
    for name, native, reference in zip(names,actual,expected):
        reference=json.loads(json.dumps(reference))
        if native!=reference:
            differences=[key for key in reference if native.get(key)!=reference[key]]
            failures.append(dict(name=name,fields=differences,error=native.get("error")))
    # Reproducible raw corpus, native/reference outputs and dependency provenance.
    (directory/"cases.jsonl").write_text("".join(json.dumps(case)+"\n" for case in cases))
    (directory/"native.json").write_text(json.dumps(actual))
    (directory/"upstream.json").write_text(json.dumps(expected))
    manifest=dict(pin=PIN,source_sha256=hashes,transformers=transformers.__version__,torch=torch.__version__,
        checkpoint=str(Path(model).resolve()),processor_sha256={name:hashlib.sha256(Path(model,name).read_bytes()).hexdigest()
        for name in ["config.json","preprocessor_config.json","tokenizer.json","tokenizer_config.json"]},
        media_sha256=media_hashes,cases=len(cases),failures=failures)
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    if failures:
        raise AssertionError(json.dumps(failures,indent=2))
    print(f"pinned multimodal CPU differential: {len(cases)}/{len(cases)} exact")
    if temporary:
        temporary.cleanup()


if __name__ == "__main__":
    main()
