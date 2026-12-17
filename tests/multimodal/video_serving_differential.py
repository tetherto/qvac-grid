"""Serving factory -> shared items/transport against the frozen SGLang processor."""
import ast
import asyncio
import base64
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if venv and Path(python).is_file() and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    model = os.environ.get("QVAC_GRID_TEST_QWEN3_5_MODEL")
    manifest = os.environ.get("QVAC_GRID_TEST_VIDEO_LIBRARY_MANIFEST")
    ffmpeg = os.environ.get("QVAC_GRID_TEST_FFMPEG")
    scratch = os.environ.get("TMPDIR")
    if not all([source, model, manifest, ffmpeg, scratch]) or not all(Path(p).is_file() for p in [manifest, ffmpeg]) or not Path(model, "video_preprocessor_config.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: T source/runtime, checkpoint, codec manifest, FFmpeg and TMPDIR required")
        return 77
    device = sys.argv[2] if len(sys.argv)>2 else "cpu"
    os.environ["SGLANG_USE_CPU_ENGINE"] = "1" if device == "cpu" else "0"
    os.environ["QVAC_GRID_VIDEO_LIBRARY_MANIFEST"] = manifest
    import numpy as np
    import torch
    import torchvision
    from torchvision.transforms import InterpolationMode
    from transformers import AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from PIL import Image
    if device != "cpu" and not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA device required")
        return 77
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(source)/"python"))
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper
    from sglang.srt.utils.device import is_cpu
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.managers.req_types import MultimodalDataItem
    from sglang.srt.multimodal.cache import identity
    root = Path(source)/"python/sglang/srt"
    ns = dict(np=np, torch=torch, torchvision=torchvision, math=math, time=time,
              logger=logging.getLogger(__name__), VideoDecoderWrapper=VideoDecoderWrapper,
              InterpolationMode=InterpolationMode, is_cpu=is_cpu, Modality=Modality,
              FRAME_FACTOR=2, IMAGE_FACTOR=28, MIN_PIXELS=4*28*28, MAX_PIXELS=16384*28*28,
              MAX_RATIO=200, FPS=2., FPS_MIN_FRAMES=4, FPS_MAX_FRAMES=768,
              VIDEO_MIN_PIXELS=128*28*28, VIDEO_MAX_PIXELS=768*28*28,
              VIDEO_TOTAL_PIXELS=int(128000*28*28*.9))

    def extract(path, names, digest, cls=None):
        raw = (root/path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, path
        nodes = ast.parse(raw).body
        if cls:
            nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls).body
        nodes = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
        assert len(nodes) == len(names)
        for n in nodes:
            n.decorator_list = []
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), "T/"+path, "exec"), ns)

    qhash = "017f7727c7650bba3e24857f27d8789c58762cba2d8dbe69816950045a349727"
    extract("multimodal/processors/qwen_vl.py", {"round_by_factor", "ceil_by_factor", "floor_by_factor", "smart_resize", "smart_nframes", "preprocess_video", "_get_processor_video_config"}, qhash)
    ns["QWEN_VIDEO_PREPROCESS_CONFIG_KEYS"] = frozenset(["fps", "nframes", "min_frames", "max_frames", "min_pixels", "max_pixels", "total_pixels", "resized_height", "resized_width"])
    extract("multimodal/processors/qwen_vl.py", {"build_input_ids_with_timestamps"}, qhash, "QwenVLImageProcessor")
    extract("layers/rotary_embedding/mrope_rope_index.py", {"get_rope_index"}, "bd334526334db73b8ad365ec42676cda664f0da0fdde667140d640251890707d")
    ns["PreprocessFingerprintProvider"] = identity.PreprocessFingerprintProvider
    extract("multimodal/processors/base_processor.py", {"preprocess_fingerprint_payload"}, "61c29e407426eade817730e3f386616111318faeffb2436b692cc1730c21a839", "BaseMultimodalProcessor")
    cfg = json.loads(Path(model, "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    im, vi, start, end = [cfg[k] for k in ["image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"]]
    merge = cfg["vision_config"]["spatial_merge_size"]
    owner = SimpleNamespace(IM_TOKEN_ID=im, VIDEO_TOKEN_ID=vi, spatial_merge_size=merge,
                            vision_start_token_id=start, vision_end_token_id=end,
                            _processor=SimpleNamespace(tokenizer=tokenizer))
    Wrapper = type("Qwen3VLProcessor", (), dict(__module__="transformers.models.qwen3_vl.processing_qwen3_vl"))
    Processor = type("QwenVLImageProcessor", (), dict(__module__="sglang.srt.multimodal.processors.qwen_vl"))

    def oracle(c, video_paths, image_paths):
        settings = c.get("config", {})
        video_config = settings.get("video", {})
        images = [Image.open(p).convert("RGB") for p in image_paths]
        image_ret = Qwen2VLImageProcessor.from_pretrained(model, local_files_only=True)(images=images, return_tensors="pt", device=device, **settings.get("image", {})) if images else None
        image_grids = image_ret.image_grid_thw if images else []
        videos, grids, timestamps = [], [], []
        for path in video_paths:
            with VideoDecoderWrapper(path.read_bytes(), device="cpu" if device=="cpu" else "cuda", num_decode_threads=1) as decoder:
                frames, meta = asyncio.run(ns["preprocess_video"](decoder, video_config=video_config))
            vp = Qwen3VLVideoProcessor.from_pretrained(model, local_files_only=True)
            filtered = ns["_get_processor_video_config"](video_config, [meta])
            ret = vp(videos=[frames], return_tensors="pt", do_sample_frames=False, device=device, **filtered)
            videos.append(ret.pixel_values_videos)
            grids.append(ret.video_grid_thw[0])
            timestamps.append(Qwen3VLProcessor._calculate_timestamps(None, meta["frames_indices"], meta["fps"], vp.temporal_patch_size))
        vg = torch.stack(grids)
        prompt, offsets, modalities = ns["build_input_ids_with_timestamps"](owner, tokenizer.encode(c["prompt"]), None, image_grids, vg, timestamps)
        positions, delta = ns["get_rope_index"](merge, im, vi, start, cfg["model_type"], input_ids=torch.tensor([prompt]), image_grid_thw=image_grids if images else None, video_grid_thw=vg)
        upstream = Processor();upstream._processor = Wrapper();upstream.gpu_image_decode = True
        upstream.image_processor_backend = "auto";upstream._feature_transport = SimpleNamespace(mm_feature_transport="cpu")
        upstream.image_config = settings.get("image", {});upstream.video_config = video_config;upstream.audio_config = {}
        upstream.preprocess_fingerprint_payload = lambda: ns["preprocess_fingerprint_payload"](upstream)
        old_mm, old_model = identity.get_mm, identity.get_model
        try:
            identity.get_mm = lambda: SimpleNamespace(disable_fast_image_processor=False, mm_process_config=settings)
            identity.get_model = lambda: SimpleNamespace(revision=None)
            fingerprint = identity.build_processor_fingerprint(upstream, SimpleNamespace(to_dict=lambda: cfg))
        finally:
            identity.get_mm, identity.get_model = old_mm, old_model
        items, padded = [], list(prompt)
        for modality, features, shapes in [(Modality.IMAGE, image_ret.pixel_values if images else [], image_grids), (Modality.VIDEO, torch.cat(videos), vg)]:
            spans = [list(map(int, o)) for o, m in zip(offsets, modalities) if m == modality]
            consumed = frame = 0
            for grid in shapes:
                patches = int(grid.prod());feature = features[consumed:consumed+patches].cpu().contiguous();consumed += patches
                count = 1 if modality == Modality.IMAGE else int(grid[0])
                item = MultimodalDataItem(modality=modality, feature=feature, offsets=spans[frame:frame+count])
                frame += count
                item.model_specific_data[("image" if modality == Modality.IMAGE else "video")+"_grid_thw"] = grid.unsqueeze(0).contiguous()
                item.bind_processor_fingerprint(fingerprint);item.set_pad_value()
                for a, b in item.offsets:
                    padded[a:b+1] = [item.pad_values[i%4] for i in range(b-a+1)]
                items.append(dict(modality="image" if modality == Modality.IMAGE else "video", hash=item.hash,
                    pad_values=list(item.pad_values), sha256=hashlib.sha256(feature.numpy().tobytes()).hexdigest(),
                    shape=list(feature.shape), dtype=str(feature.dtype).removeprefix("torch."), grid=grid.tolist(), offsets=item.offsets))
        return dict(input_ids=list(map(int, prompt)), padded_input_ids=padded, positions=positions.flatten().tolist(), delta=int(delta.item()), items=items)

    cases, expected = [], []
    with tempfile.TemporaryDirectory(prefix="video-serving-", dir=scratch) as folder:
        d = Path(folder)
        clips = []
        for i, (size, rate) in enumerate([("64x48", "25"), ("84x62", "30000/1001")]):
            path = d/f"clip{i}.mkv"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}", "-frames:v", "17", "-c:v", "ffv1", "-pix_fmt", "bgr0", "-y", str(path)], check=True)
            clips.append(path)
        picture = d/"image.png"
        Image.fromarray(np.arange(48*64*3, dtype=np.uint8).reshape(48, 64, 3)).save(picture)
        image_span, video_span = "<|vision_start|><|image_pad|><|vision_end|>", "<|vision_start|><|video_pad|><|vision_end|>"
        for mode in range(4):
            for opts in [{}, {"nframes":2}, {"nframes":8, "min_pixels":3136, "max_pixels":9000},
                         {"fps":1.5, "min_frames":4, "max_frames":8, "total_pixels":12000},
                         {"nframes":4, "size":{"shortest_edge":2048, "longest_edge":16384}},
                         {"nframes":4, "cap_pixels_per_frame":True, "max_video_tokens":32}]:
                paths = clips if mode >= 2 else clips[:1]
                images = [picture] if mode%2 else []
                prompt = "Describe " + video_span + (" compared to "+image_span if images else "") + (" then "+video_span if len(paths)>1 else "") + "."
                for form in ["path", "file", "base64", "data"]:
                    def source(p):
                        encoded = base64.b64encode(p.read_bytes()).decode()
                        return str(p) if form == "path" else p.as_uri() if form == "file" else encoded if form == "base64" else "data:video/mp4;base64,"+encoded
                    if device != "cpu" and form != "path":
                        continue
                    c = dict(prompt=prompt, video_data=[source(p) for p in paths], image_data=[str(p) for p in images], config={"video":opts})
                    cases.append(c);expected.append(oracle(c, paths, images))
        # Invalid selection and request errors pass through the real factory.
        for opts in [{"nframes":1}, {"nframes":4, "fps":2}, {"min_pixels":100, "max_pixels":90}]:
            c = dict(prompt="Describe "+video_span, video_data=str(clips[0]), config={"video":opts})
            cases.append(c)
            try: expected.append(oracle(c, clips[:1], []))
            except (ValueError, RuntimeError, AssertionError): expected.append(None)
        for change in [dict(cancel=True), dict(video_data="data:video/mp4;base64,YmFk"), dict(video_data="https://example.invalid/video.mp4")]:
            cases.append(dict(prompt="Describe "+video_span, video_data=str(clips[0]), **({} if "video_data" in change else change)) | change);expected.append(None)
        result = subprocess.run([sys.argv[1], model, device], input="".join(json.dumps(c)+"\n" for c in cases), text=True, capture_output=True, check=True)
        actual = [json.loads(line) for line in result.stdout.splitlines()]
        assert len(actual) == len(expected), (len(actual), len(expected), result.stderr)
        for i, (a, e) in enumerate(zip(actual, expected)):
            if not (("error" in a) if e is None else a == e):
                different = [k for k in a if e is not None and a[k] != e.get(k)]
                raise AssertionError((i, different, a.get("items", a), e.get("items", e) if e else e))
    print(f"video serving contracts: {len(cases)} exact/error T cases; factory, pixels, prompt IDs, positions, identities, media forms, repeat, cache bypass, cancellation, wire ownership and position chunks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
