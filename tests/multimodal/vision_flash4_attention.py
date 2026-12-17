"""SGLang SM10x vision FA4 differential for the native shared launcher."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


# Geometry/layout coverage, independent of any model or TP configuration.
# Each geometry is one encoder configuration; its length sets cover both FA4
# q_stage modules and several image sizes served by the same compiled kernels.
SPECS = [("bfloat16", 8, 8, 64, 64, [[64, 80], [5, 300, 17]], False),
         ("bfloat16", 6, 2, 80, 80, [[5, 40], [5, 193, 17]], False),
         ("float16", 4, 2, 128, 128, [[129, 257], [33, 64]], True),
         ("bfloat16", 4, 4, 192, 128, [[7, 133], [100]], False),
         ("bfloat16", 4, 4, 256, 256, [[64, 200], [96]], False)]


def reference(root, selected):
    source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
    hashes = {}
    for relative in ("python/sglang/srt/layers/attention/vision.py",
                     "python/sglang/kernels/ops/attention/flash_attention_v4.py",
                     "python/sglang/kernels/ops/attention/flash_attn/cute/interface.py",
                     "python/sglang/kernels/ops/attention/flash_attn/cute/utils.py"):
        data = (source / relative).read_bytes()
        assert data == subprocess.check_output(["git", "-C", str(source), "show", f"{PIN}:{relative}"])
        hashes[relative] = hashlib.sha256(data).hexdigest()
    sys.path.insert(0, str(source / "python"))
    os.environ["SGLANG_CUTE_AOT_CACHE_DIR"] = ""
    import torch
    from safetensors.torch import save_file
    # vision.py VisionFlash4Attention -> flash_attn_func(ver=4).
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
    dtype, heads, kv, dim, vdim, sets, strided_qk = SPECS[selected]
    case = dict(name=f"case{selected}", dtype=dtype, heads=heads, kv_heads=kv, head_dim=dim,
                head_dim_v=vdim, scale=dim ** -0.5, sets=[])
    tensors = {}
    with torch.inference_mode():
        for index, lengths in enumerate(sets):
            torch.manual_seed(1234 + 16 * selected + index)
            values = {}
            for name, nh, width in (("q", heads, dim), ("k", kv, dim), ("v", kv, vdim)):
                stride = [(3 if name == "v" or strided_qk else 1) * nh * width, width, 1]
                values[name] = torch.empty_strided((sum(lengths), nh, width), stride,
                    dtype=getattr(torch, dtype), device="cuda").normal_()
                case.setdefault(name + "_stride", stride)
            offsets = [0]
            for length in lengths:
                offsets.append(offsets[-1] + length)
            values["cu"] = torch.tensor(offsets, dtype=torch.int32, device="cuda")
            expected = flash_attn_varlen_func(values["q"], values["k"], values["v"],
                cu_seqlens_q=values["cu"], cu_seqlens_k=values["cu"], max_seqlen_q=max(lengths),
                max_seqlen_k=max(lengths), softmax_scale=case["scale"])
            values["output"] = expected[0] if isinstance(expected, tuple) else expected
            tensors.update({f"set{index}.{name}": value for name, value in values.items()})
            case["sets"].append(dict(lengths=lengths))
    directory = root / case["name"]
    directory.mkdir()
    save_file({name: value.detach().cpu().contiguous() for name, value in tensors.items()},
              str(directory / "model.safetensors"))
    (directory / "model.safetensors.index.json").write_text(json.dumps(
        dict(weight_map={name: "model.safetensors" for name in tensors})) + "\n")
    (root / "cases.json").write_text(json.dumps([case], indent=2) + "\n")
    (root / "reference.json").write_text(json.dumps(dict(pin=PIN, source_sha256=hashes,
        backend="fa4", torch=torch.__version__, cases=1), indent=2) + "\n")


def references(root):
    # A geometry is a separate encoder configuration. Isolate the reference's
    # process-local dispatch/compile state just as independent model launches do.
    cases = []
    provenance = None
    for index in range(len(SPECS)):
        directory = root / f"geometry{index}"
        directory.mkdir()
        with (directory / "reference.log").open("w") as log:
            subprocess.run([sys.executable, __file__, "--reference-case", str(directory), str(index)],
                stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
        records = json.loads((directory / "cases.json").read_text())
        assert len(records) == 1
        records[0]["name"] = f"geometry{index}/" + records[0]["name"]
        cases.extend(records)
        identity = json.loads((directory / "reference.json").read_text())
        if provenance is not None:
            assert identity == provenance
        provenance = identity
    provenance["cases"] = len(cases)
    provenance["independent_geometry_processes"] = True
    (root / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    (root / "reference.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        python = str(Path(venv) / "bin/python")
        os.execv(python, [python, *sys.argv])
    if sys.argv[1] == "--reference":
        references(Path(sys.argv[2])); return
    if sys.argv[1] == "--reference-case":
        reference(Path(sys.argv[2]), int(sys.argv[3])); return
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        print("QVAC_GRID_TEST_SKIPPED: claimed SM10x GPU required"); return
    root = Path(os.environ["QVAC_GRID_MM_EVIDENCE_DIR"]) / "native-fa4"
    root.mkdir(parents=True)
    with (root / "reference.log").open("w") as log:
        subprocess.run([sys.executable, __file__, "--reference", str(root)],
            stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    with (root / "native.log").open("w") as log:
        subprocess.run([sys.argv[1], str(root), os.environ["QVAC_GRID_TEST_VISION_MANIFEST"]],
            stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    print((root / "native.log").read_text())


if __name__ == "__main__":
    main()
