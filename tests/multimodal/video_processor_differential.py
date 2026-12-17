"""Frozen SGLang video preprocessing and its configured Transformers backend."""
import ast
import asyncio
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python required")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    manifest = os.environ.get("QVAC_GRID_TEST_VIDEO_LIBRARY_MANIFEST")
    ffmpeg = os.environ.get("QVAC_GRID_TEST_FFMPEG")
    scratch = os.environ.get("TMPDIR")
    if (not all([source, manifest, ffmpeg, scratch]) or
            not all(Path(p).is_file() for p in [manifest, ffmpeg]) or
            not Path(scratch).is_dir() or
            not (Path(source)/"python/sglang/srt/multimodal/processors/qwen_vl.py").is_file()):
        print("QVAC_GRID_TEST_SKIPPED: T source/runtime, codec manifest, FFmpeg and TMPDIR required")
        return 77
    if not all(Path(p).is_file() for k, p in json.loads(Path(manifest).read_text()).items()
               if k in ("core", "custom_ops")):
        print("QVAC_GRID_TEST_SKIPPED: compiled codec libraries required")
        return 77

    # Exercise the reference's actual CPU engine branch; otherwise its tensor
    # wrapper pins CPU frames through CUDA even when decoder(device="cpu") is
    # used.
    os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
    import numpy as np
    import torch
    import torchvision
    from torchvision.transforms import InterpolationMode
    from transformers.models.qwen3_vl import video_processing_qwen3_vl as hf
    from transformers.models.qwen3_vl import processing_qwen3_vl as processing
    assert hashlib.sha256(Path(hf.__file__).read_bytes()).hexdigest() == "1d7be665171c8441108b43f179759fa39a35a5a132c14a142a296fc295299b7a"
    assert hashlib.sha256(Path(processing.__file__).read_bytes()).hexdigest() == "02d50224d9dc9ce38690cfa6a0106be897f619444ebe3ff7ba38cbcdda9e3ef2"
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(source)/"python"))
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper
    from sglang.srt.utils.device import is_cpu
    raw = (Path(source)/"python/sglang/srt/multimodal/processors/qwen_vl.py").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "017f7727c7650bba3e24857f27d8789c58762cba2d8dbe69816950045a349727"
    names = {"round_by_factor", "ceil_by_factor", "floor_by_factor", "smart_resize", "smart_nframes", "preprocess_video"}
    nodes = [n for n in ast.parse(raw).body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    ns = dict(np=np, torch=torch, torchvision=torchvision, math=math, time=time,
              logger=logging.getLogger(__name__), VideoDecoderWrapper=VideoDecoderWrapper,
              InterpolationMode=InterpolationMode, is_cpu=is_cpu,
              FRAME_FACTOR=2, IMAGE_FACTOR=28, MIN_PIXELS=4*28*28,
              MAX_PIXELS=16384*28*28, MAX_RATIO=200, FPS=2., FPS_MIN_FRAMES=4,
              FPS_MAX_FRAMES=768, VIDEO_MIN_PIXELS=128*28*28,
              VIDEO_MAX_PIXELS=768*28*28, VIDEO_TOTAL_PIXELS=int(128000*28*28*.9))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "T/qwen_vl.py", "exec"), ns)
    base = dict(patch_size=16, temporal_patch_size=2, merge_size=2,
                do_resize=True, do_rescale=True, do_normalize=True, resample=3,
                rescale_factor=1/255, mean=[.5]*3, std=[.5]*3)
    cases, expected = [], []

    def policy(c):
        cfg = c["config"]
        maximum = c["max_pixels"]
        if c["cap"]:
            factor = cfg["patch_size"]*cfg["merge_size"]
            maximum = max(min(c["max_video_tokens"]*factor**2, maximum//c["frames"]),
                          int(c["min_pixels"]*1.05))*c["frames"]
        return hf.smart_resize(c["frames"], c["height"], c["width"],
                               cfg["temporal_patch_size"], cfg["patch_size"]*cfg["merge_size"],
                               c["min_pixels"], maximum)

    def processed(c, video, metadata):
        cfg = c["config"]
        p = hf.Qwen3VLVideoProcessor(patch_size=cfg["patch_size"],
             temporal_patch_size=cfg["temporal_patch_size"], merge_size=cfg["merge_size"],
             max_video_tokens=c["max_video_tokens"])
        before = video.clone()
        result = p(videos=[video], do_sample_frames=False, return_tensors="pt",
                   size=dict(shortest_edge=c["min_pixels"], longest_edge=c["max_pixels"]),
                   do_resize=cfg["do_resize"], do_rescale=cfg["do_rescale"], do_normalize=cfg["do_normalize"],
                   rescale_factor=cfg["rescale_factor"], image_mean=cfg["mean"], image_std=cfg["std"],
                   resample=cfg["resample"], cap_pixels_per_frame=c["cap"])
        assert torch.equal(before, video)
        pixels = result["pixel_values_videos"]
        return dict(shape=list(pixels.shape), dtype=str(pixels.dtype).removeprefix("torch."),
                    sha256=hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),
                    grid=result["video_grid_thw"][0].tolist(),
                    timestamps=processing.Qwen3VLProcessor._calculate_timestamps(
                        None, list(metadata["frames_indices"]), metadata["fps"], cfg["temporal_patch_size"]),
                    preprocess_shape=list(video.shape), preprocess_sha256=hashlib.sha256(video.contiguous().numpy().tobytes()).hexdigest(),
                    indices=list(metadata["frames_indices"]), fps=metadata["fps"], duration=metadata["duration"],
                    total_num_frames=metadata["total_num_frames"])

    rng = random.Random(42)
    for _ in range(600):
        c = dict(op="resize", frames=rng.choice([1,2,3,4,7,16,31,128]),
                 height=rng.randint(1,4096), width=rng.randint(1,4096),
                 config=dict(base,temporal_patch_size=rng.choice([1,2,3,4])),
                 min_pixels=rng.choice([3136,131072,100352]), max_pixels=rng.choice([50000,786432,5000000]),
                 cap=rng.choice([True,False]), max_video_tokens=rng.choice([32,128,768]))
        cases.append(c)
        try:
            h, w = policy(c)
            expected.append(dict(height=h,width=w))
        except ValueError:
            expected.append(None)

    for i in range(100):
        cfg = dict(base, temporal_patch_size=rng.choice([1,2,3,4]), patch_size=rng.choice([4,8,16]),
                   do_resize=i%5!=0, resample=rng.choice([0,2,3]),
                   do_rescale=i%4!=0, do_normalize=i%3!=0)
        if not cfg["do_normalize"]:
            cfg["std"] = [0.]*3  # unused normalization options must stay unused
        n,h,w = rng.choice([2,3,4,5,8]),rng.choice([32,48,64]),rng.choice([32,64,96])
        c = dict(op="frames",frames=n,height=h,width=w,config=cfg,
                 indices=[j*3 for j in range(n)],fps=rng.choice([.5,23.976,29.97,60]),
                 min_pixels=512,max_pixels=rng.choice([4096,16384]),cap=i%2==0,max_video_tokens=32)
        cases.append(c)
        video = torch.arange(n*3*h*w).remainder(256).to(torch.uint8).reshape(n,3,h,w)
        try:
            expected.append(processed(c,video,dict(frames_indices=c["indices"],fps=c["fps"],duration=100/c["fps"],total_num_frames=100)))
        except (ValueError,RuntimeError):
            expected.append(None)
        if i<5:
            for when in [1,2]:
                cases.append(dict(c,cancel=when));expected.append(None)

    with tempfile.TemporaryDirectory(prefix="video-processor-",dir=scratch) as d:
        root = Path(d)
        for i, (size,rate,extra) in enumerate([
            ("64x48","25",[]), ("84x62","30000/1001",[]),
            ("31x23","7",[]), ("96x64","25",["-vf","setpts=N/25/TB+floor(N/3)*0.04/TB","-fps_mode","vfr"]),
            ("84x62","30000/1001",[]),
        ]):
            rotated = i == 4
            path=root/f"fixture{i}.{'mp4' if rotated else 'mkv'}"
            subprocess.run([ffmpeg,"-v","error","-f","lavfi","-i",f"testsrc=size={size}:rate={rate}",
                            "-frames:v","17","-c:v","mpeg4" if rotated else "ffv1",
                            "-pix_fmt","yuv420p" if rotated else "bgr0",*extra,"-y",str(path)],check=True)
            if rotated:
                target=root/"rotated.mp4"
                subprocess.run([ffmpeg,"-v","error","-i",str(path),"-c","copy",
                                "-metadata:s:v:0","rotate=90","-y",str(target)],check=True)
                path=target
            for options in [{}, {"nframes":2}, {"nframes":8,"min_pixels":3136,"max_pixels":9000},
                            {"fps":1.5,"min_frames":4,"max_frames":8,"total_pixels":12000},
                            {"nframes":4,"resized_height":55,"resized_width":83}, {"nframes":1},
                            {"nframes":4,"fps":2}, {"min_pixels":100,"max_pixels":90}]:
                c=dict(op="decode",path=str(path),options=options,config=base,min_pixels=2048,max_pixels=16384,cap=False,max_video_tokens=768)
                cases.append(c)
                try:
                    with VideoDecoderWrapper(path.read_bytes(),device="cpu",num_decode_threads=1) as decoder:
                        video,metadata=asyncio.run(ns["preprocess_video"](decoder,video_config=options))
                    expected.append(processed(c,video,metadata))
                except (ValueError,RuntimeError,AssertionError) as error:
                    print(f"T decode/processor error: {options}: {error}",file=sys.stderr)
                    expected.append(None)
        result=subprocess.run([sys.argv[1],manifest],input="".join(json.dumps(c)+"\n" for c in cases),
                              text=True,capture_output=True,check=True)
        actual=[json.loads(line) for line in result.stdout.splitlines()]
        assert len(actual)==len(expected),(len(actual),len(expected),result.stderr)
        for index,(c,a,e) in enumerate(zip(cases,actual,expected)):
            assert ("error" in a) if e is None else a==e,(index,c,a,e)
    print(f"video processor: {len(cases)} exact/error T cases; pixels, temporal patches, grids, timestamps, source ownership and cancellation")
    return 0


if __name__=="__main__":
    sys.exit(main())
