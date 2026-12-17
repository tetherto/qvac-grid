"""Pinned context_attention_fwd differential, including packed QKV strides."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def reference(root):
    import torch
    from safetensors.torch import save_file
    from sglang.kernels.ops.attention.prefill_attention import context_attention_fwd
    path = Path(context_attention_fwd.__code__.co_filename)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "849a9de9135c3b3d8d3554b137799e2bb4b91e4f7c496254be17941d93eeb7fd", path
    cases = []
    torch.manual_seed(924)
    for case, (dtype, heads, kv, dim, lengths) in enumerate([
        (torch.bfloat16, 4, 4, 64, [5, 129, 17]),
        (torch.bfloat16, 6, 2, 80, [193, 4]),
        (torch.float16, 4, 2, 128, [1, 128, 257])]):
        tensors = {}
        offsets = [0]
        for n in lengths:
            offsets.append(offsets[-1] + n)
        q, k, v = [torch.empty_strided((sum(lengths), h, dim), (3*h*dim, dim, 1),
                      dtype=dtype, device="cuda").normal_() for h in (heads, kv, kv)]
        cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)
        lens = cu[1:] - cu[:-1]
        output = torch.empty_like(q)
        context_attention_fwd(q, k, v, output, cu, lens, max(lengths), is_causal=False, sm_scale=dim**-.5)
        directory = root / f"case{case}"
        directory.mkdir()
        tensors = dict(q=q, k=k, v=v, output=output)
        save_file({n: t.cpu().contiguous() for n, t in tensors.items()}, str(directory / "model.safetensors"))
        (directory / "model.safetensors.index.json").write_text(json.dumps(
            dict(weight_map={n: "model.safetensors" for n in tensors})))
        cases.append(dict(name=directory.name, lengths=lengths, heads=heads, kv=kv, dim=dim,
                          dtype=str(dtype).split(".")[-1]))
    (root / "cases.json").write_text(json.dumps(cases))


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(str(Path(venv)/"bin/python"), [str(Path(venv)/"bin/python"), *sys.argv])
    if sys.argv[1] == "--reference":
        reference(Path(sys.argv[2])); return
    parent = Path(os.environ.get("QVAC_GRID_TEST_OUTPUT_ROOT", os.environ.get("TMPDIR", os.getcwd())))
    root = Path(tempfile.mkdtemp(prefix="vision-triton-", dir=parent))
    with (root / "reference.log").open("w") as log:
        subprocess.run([sys.executable, __file__, "--reference", str(root)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run([sys.argv[1], str(root), sys.argv[2]], check=True)


if __name__ == "__main__":
    main()
