"""Actual fast CUDA preprocessing versus the pinned Transformers processor."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        interpreter = str(Path(venv) / "bin/python")
        os.execv(interpreter, [interpreter, *sys.argv])
    model = os.environ.get("QVAC_GRID_TEST_QWEN3_5_MODEL")
    if not model or not Path(model, "preprocessor_config.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: Qwen processor checkpoint missing")
        return
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required for actual fast preprocessing")
        return
    assert transformers.__version__ == "5.19.0"
    processor = AutoProcessor.from_pretrained(model, use_fast=True)
    evidence = Path(os.environ["QVAC_GRID_MM_EVIDENCE_DIR"]) / "processor-cuda"
    evidence.mkdir(exist_ok=True, parents=True)
    cases = []
    expected = []
    for i, (width, height) in enumerate([(224,224), (317,193), (61,97), (1009,367)]):
        image = Image.new("RGB", (width,height))
        image.putdata([((x*7+i*37)%256,(y*11+i*61)%256,((x+y)*13+i*17)%256)
                       for y in range(height) for x in range(width)])
        data = io.BytesIO()
        image.save(data, format="PNG")
        (evidence / f"image{i}.png").write_bytes(data.getvalue())
        for mode in [3, 2, 0]:
            result = processor.image_processor(images=[image], device="cuda:0", return_tensors="pt", resample=mode)
            feature = result["pixel_values"].cpu().contiguous()
            expected.append(dict(feature_sha256=hashlib.sha256(feature.numpy().tobytes()).hexdigest(),
                                 shape=list(feature.shape), grid=result["image_grid_thw"].flatten().tolist()))
            cases.append(dict(images=["data:image/png;base64,"+base64.b64encode(data.getvalue()).decode()],
                              prompt="<|vision_start|><|image_pad|><|vision_end|>Describe.", kwargs=dict(resample=mode)))
    native = subprocess.run([sys.argv[1], model, "cuda:0"], input="".join(json.dumps(c)+"\n" for c in cases),
                            text=True, capture_output=True, check=True)
    rows = [json.loads(line) for line in native.stdout.splitlines()]
    assert len(rows) == len(cases), native.stderr
    checks = []
    for i, (row, reference) in enumerate(zip(rows, expected)):
        assert "error" not in row, (i, row)
        item = row["items"][0]
        checks.append(dict(case=i, **{key: item[key] == value for key, value in reference.items()}))
    report = dict(passed=all(all(v for k,v in c.items() if k!="case") for c in checks),
                  device="cuda:0", feature_transport="cpu", transformers=transformers.__version__,
                  checks=checks, expected=expected, native=rows, native_stderr=native.stderr)
    (evidence/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    assert report["passed"], checks
    print(f"fast CUDA preprocessing: {len(checks)}/12 exact features, grids and shapes")


if __name__ == "__main__":
    main()
