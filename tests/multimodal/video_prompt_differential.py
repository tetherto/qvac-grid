"""Timestamped prompt expansion and ordinal mRoPE against frozen SGLang methods."""
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python required")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    model = os.environ.get("QVAC_GRID_TEST_QWEN3_5_MODEL")
    if not source or not model or not all(Path(model, p).is_file() for p in
            ["tokenizer.json", "config.json", "preprocessor_config.json"]):
        print("QVAC_GRID_TEST_SKIPPED: T source/runtime and Qwen checkpoint required")
        return 77
    root = Path(source)/"python/sglang/srt"
    paths = {
        "multimodal/processors/qwen_vl.py": "017f7727c7650bba3e24857f27d8789c58762cba2d8dbe69816950045a349727",
        "layers/rotary_embedding/mrope_rope_index.py": "bd334526334db73b8ad365ec42676cda664f0da0fdde667140d640251890707d",
    }
    if not all((root/p).is_file() for p in paths):
        print("QVAC_GRID_TEST_SKIPPED: frozen T source required")
        return 77
    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: T torch/Transformers required")
        return 77
    torch.set_num_threads(1)
    ns = dict(torch=torch, Modality=SimpleNamespace(IMAGE="image", VIDEO="video"))
    for path, digest in paths.items():
        raw = (root/path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, path
        nodes = ast.parse(raw).body
        if path.endswith("qwen_vl.py"):
            nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "QwenVLImageProcessor").body
            name = "build_input_ids_with_timestamps"
        else:
            name = "get_rope_index"
        node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), "T/"+path, "exec"), ns)
    cfg = json.loads(Path(model, "config.json").read_text())
    merge = cfg["vision_config"]["spatial_merge_size"]
    image, video, start, end = [cfg[k] for k in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    owner = SimpleNamespace(IM_TOKEN_ID=image, VIDEO_TOKEN_ID=video,
        spatial_merge_size=merge, vision_start_token_id=start, vision_end_token_id=end,
        _processor=SimpleNamespace(tokenizer=tokenizer))
    rng = random.Random(71)
    cases = []
    # Binary-exact ties, signed zero, near ties and ordinary source-index/fps
    # values exercise Python's fixed-one-decimal formatting through real BPE.
    special_times = [-0.0, 0., .05, .15, .25, .35, .75, 1.25, 9.95,
                     59.95, 99.95, 3599.95, -1.25, 1e20, 1e-10]
    for i in range(300):
        ids = tokenizer.encode("Describe the sequence: ", add_special_tokens=False)
        images, videos, timestamps = [], [], []
        for j in range(rng.randint(1,5)):
            is_video = rng.choice([True,False]) if i>=20 else True
            grid = [rng.randint(1,5) if is_video else 1,
                    merge*rng.randint(1,8), merge*rng.randint(1,8)]
            if is_video:
                videos.append(grid)
                timestamps.append([special_times[(i+f)%len(special_times)] if i<30
                                   else (j*120+f*2)/(30000/1001) for f in range(grid[0])])
            else:
                images.append(grid)
            ids += [start,video if is_video else image,end]
            ids += tokenizer.encode(" next " if j%2 else "", add_special_tokens=False)
        ids += tokenizer.encode("What changed?", add_special_tokens=False)
        cases.append(dict(input_ids=ids, images=images, videos=videos, timestamps=timestamps))
    # Text/image controls and the reference's non-vision-token preceding
    # placeholder rule.
    cases += [dict(input_ids=[42,43,44], images=[], videos=[], timestamps=[]),
              dict(input_ids=[42,start], images=[], videos=[], timestamps=[]),
              dict(input_ids=[42,image,end,43],images=[[1,4,6]],videos=[],timestamps=[])]
    # Missing grids/timestamps and overlapping raw placeholders must reject.
    cases += [dict(input_ids=[start,video,end],images=[],videos=[],timestamps=[]),
              dict(input_ids=[start,video,end],images=[],videos=[[2,4,4]],timestamps=[[0.]]),
              dict(input_ids=[start,image,video,end],images=[[1,4,4]],videos=[[1,4,4]],timestamps=[[0.]])]
    expected = []
    for c in cases:
        try:
            images = torch.tensor(c["images"], dtype=torch.long).reshape(-1,3) if c["images"] else None
            videos = torch.tensor(c["videos"], dtype=torch.long).reshape(-1,3) if c["videos"] else None
            ids, offsets, modalities = ns["build_input_ids_with_timestamps"](owner,c["input_ids"],None,images,videos,c["timestamps"])
            outputs = []
            for model_type in ["qwen3_vl", "qwen3_5", "qwen3_5_moe", "qwen4_exp"]:
                pos, delta = ns["get_rope_index"](merge,image,video,start,model_type,
                    input_ids=torch.tensor([ids]),image_grid_thw=images,video_grid_thw=videos)
                outputs.append(dict(input_ids=ids,offsets=[list(x) for x in offsets],modalities=modalities,
                                    positions=pos.flatten().tolist(),delta=delta.item()))
            assert all(x==outputs[0] for x in outputs)
            expected.append(outputs[0])
        except (IndexError, TypeError, AssertionError, RuntimeError, ValueError):
            expected.append(None)
    result = subprocess.run([sys.argv[1],model],input="".join(json.dumps(c)+"\n" for c in cases),
                            text=True,capture_output=True,check=True)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual)==len(expected),(len(actual),len(expected),result.stderr)
    for i,(c,a,e) in enumerate(zip(cases,actual,expected)):
        assert ("error" in a) if e is None else a==e,(i,c,a,e)
    print(f"video prompt/mRoPE: {len(cases)} exact/error T cases; timestamp BPE, mixed media offsets/order, per-frame positions/delta; four T family dispatches agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
