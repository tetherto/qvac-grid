"""SGLang's separate FA3 wheel versus native paged MHA, including native graph replay."""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    manifest = os.environ.get("QVAC_GRID_TEST_FA3_MANIFEST")
    scratch = os.environ.get("TMPDIR")
    if not venv or not manifest or not scratch:
        print("QVAC_GRID_TEST_SKIPPED: upstream venv / FA3 manifest / TMPDIR missing")
        return
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        subprocess.run([str(Path(venv, "bin/python")), __file__, sys.argv[1]], check=True)
        return
    import torch
    from sgl_fa3 import flash_attn_with_kvcache
    assert importlib.metadata.version("sgl-fa3") == "0.1.0", "not T's FA3 wheel"
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: GPU missing")
        return
    cases = []
    for page in [16, 64]:
        for heads, kv_heads in [(24, 4), (12, 2)]:
            for lengths, queries in [([17, 65], [1, 1]), ([17, 65], [3, 7]), ([1025], [1])]:
                for deterministic in [False, True]:
                    cases.append(dict(page_size=page, heads=heads, kv_heads=kv_heads,
                        head_dim=256, lengths=lengths, queries=queries,
                        decode=all(q == 1 for q in queries), deterministic=deterministic))
    # Sliding, noncausal DFlash attention. Exercise a non-unit scale for both
    # paged stores and the FA3 descale tensors. Inputs on the wire stay BF16.
    for queries in [[1, 1], [8, 8]]:
        cases.append(dict(page_size=64, heads=12, kv_heads=4, head_dim=128,
                          lengths=[37, 97], queries=queries, decode=max(queries) == 1,
                          deterministic=True, fp8=True, k_scale=0.5, v_scale=2., window=31))
    with tempfile.TemporaryDirectory(dir=scratch, prefix="target-fa3-") as directory:
        root = Path(directory)
        proc = subprocess.Popen([sys.argv[1], manifest], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True)
        try:
            for index, case in enumerate(cases):
                page, lens, qs = case["page_size"], case["lengths"], case["queries"]
                width = (max(lens) + page - 1) // page
                pages = len(lens) * width + 1
                generator = torch.Generator().manual_seed(731 + index)
                dim = case["head_dim"]
                q = torch.randn((sum(qs), case["heads"], dim), generator=generator).bfloat16()
                k = torch.randn((pages * page, case["kv_heads"], dim), generator=generator).bfloat16()
                v = torch.randn(k.shape, generator=generator).bfloat16()
                for name, tensor in [("q", q), ("k", k), ("v", v)]:
                    path = root / (name + ".bin")
                    path.write_bytes(tensor.view(torch.uint16).numpy().tobytes())
                    case[name] = str(path)
                case["output"] = str(root / "out.bin")
                table = torch.arange(1, len(lens) * width + 1, dtype=torch.int32,
                                     device="cuda").view(len(lens), width)
                cu_q = torch.tensor([0] + qs, dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
                q, k, v = q.cuda(), k.cuda(), v.cuda()
                kwargs = {}
                if case.get("fp8"):
                    q = q.clamp(-448, 448).to(torch.float8_e4m3fn)
                    for name in ("k", "v"):
                        scale = case[name + "_scale"]
                        kwargs[name + "_descale"] = torch.full((len(lens), case["kv_heads"]),
                                                               scale, device="cuda")
                    k = (k.float() / case["k_scale"]).clamp(-448, 448).to(torch.float8_e4m3fn)
                    v = (v.float() / case["v_scale"]).clamp(-448, 448).to(torch.float8_e4m3fn)
                    kwargs["window_size"] = (case["window"], case["window"])
                expected = flash_attn_with_kvcache(q,
                    k.view(pages, page, case["kv_heads"], dim),
                    v.view(pages, page, case["kv_heads"], dim),
                    cache_seqlens=torch.tensor(lens, dtype=torch.int32, device="cuda"),
                    page_table=table, cu_seqlens_q=cu_q, max_seqlen_q=max(qs),
                    softmax_scale=dim**-.5, causal=not case.get("fp8", False), **kwargs,
                    num_splits=1 if case["deterministic"] else 0).cpu()
                proc.stdin.write(json.dumps(case) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"native exited on target FA3 case {index}")
                metadata = json.loads(line)
                assert metadata["lengths"] == lens
                assert metadata["cu_q"] == cu_q.tolist()
                actual = torch.frombuffer(bytearray(Path(case["output"]).read_bytes()),
                                          dtype=torch.bfloat16).view_as(expected)
                assert torch.equal(actual, expected), (index, case,
                    (actual.float() - expected.float()).abs().max().item())
            proc.stdin.close()
            assert proc.wait() == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    print(json.dumps(dict(target=SGLANG_COMMIT[:9], wheel="sgl-fa3==0.1.0", exact=len(cases),
                          native_decode_graph_cases=sum(c["decode"] for c in cases))))


if __name__ == "__main__":
    main()
