"""Regression for the patched SGLang QSA sparse_attn reference, not serving code."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    source = os.environ.get("QVAC_GRID_TEST_QSA_PATCHED_SOURCE")
    if not source or not (Path(source) / "python/sglang").is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_QSA_PATCHED_SOURCE")
        return 77
    if not args.worker:
        python = args.venv / "bin/python" if args.venv else None
        if python is None or not python.is_file():
            print("QVAC_GRID_TEST_SKIPPED: pinned upstream virtualenv missing")
            return 77
        env = dict(os.environ, PYTHONPATH=str(Path(source) / "python"),
                   PYTHONDONTWRITEBYTECODE="1")
        # A compiler test of the patched source, in its own process.
        env.pop("CUDA_DISABLE_PTX_JIT", None)
        return subprocess.call([str(python), __file__, "--worker"], env=env)

    import torch
    from sglang.srt.layers.attention.qsa import sparse_attn

    assert Path(sparse_attn.__file__).is_relative_to(Path(source).resolve())
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA unavailable")
        return 77
    torch.manual_seed(141)
    cases = 0
    for dim in (16, 256):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            k = torch.randn(64, 2, dim, device="cuda").to(dtype)
            v = torch.randn(64, 2, dim, device="cuda").to(dtype)
            table = torch.arange(64, device="cuda", dtype=torch.int32)[None, :]
            rows = torch.zeros(4, device="cuda", dtype=torch.int32)
            lengths = torch.full_like(rows, 64)
            for steps in (1, 2, 3):
                topk = 2051 + steps
                indices = torch.full((4, topk), -1, device="cuda", dtype=torch.int32)
                indices[0, :12] = torch.arange(12, device="cuda")
                indices[0, 2051:] = torch.arange(12, 12 + steps, device="cuda")
                # Holes spanning tiles, invalid positions, an empty row and a
                # contiguous control must all obey the valid-count contract.
                indices[1, [0, 15, 16, 33, topk - 1]] = torch.tensor(
                    [5, 64, 7, 9, 11], device="cuda", dtype=torch.int32)
                indices[3, :32] = torch.arange(32, device="cuda")
                valid = (indices >= 0) & (indices < lengths[:, None])
                counts = torch.empty_like(rows)
                cu = torch.empty(5, device="cuda", dtype=torch.int32)
                sparse_attn.qwen_sparse_fa2_cu_seqlens_triton(
                    lengths, indices, counts, cu, 4, topk)
                assert torch.equal(counts, valid.sum(1).int())
                for paged in (False, True):
                    stride = (topk + 15) // 16 * 16
                    starts = (torch.arange(5, device="cuda", dtype=torch.int32) * stride
                              if paged else cu)
                    size = 4 * stride if paged else int(cu[-1]) + 1
                    pk = torch.empty((size, 2, dim), device="cuda", dtype=torch.bfloat16)
                    pv = torch.empty_like(pk)

                    def launch():
                        sparse_attn.qwen_sparse_kv_extraction_compact_triton(
                            k, v, table, rows, indices, lengths, starts, pk, pv,
                            4, topk, zero_fill_cols=stride if paged else 0)

                    launch()  # Compile before CUDA graph capture.
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        launch()
                    for sentinel in (-17.0, 19.0):
                        pk.fill_(sentinel)
                        pv.fill_(sentinel)
                        graph.replay()
                        for row in range(4):
                            selected = indices[row][valid[row]].long()
                            begin, count = int(starts[row]), len(selected)
                            assert torch.equal(pk[begin:begin + count], k[selected].bfloat16())
                            assert torch.equal(pv[begin:begin + count], v[selected].bfloat16())
                            if paged:
                                assert torch.count_nonzero(pk[begin + count:begin + stride]) == 0
                                assert torch.count_nonzero(pv[begin + count:begin + stride]) == 0
                        if not paged:
                            assert (pk[-1] == sentinel).all() and (pv[-1] == sentinel).all()
                        cases += 1
    print(f"qsa_patched_reference: {cases} cases exact, including graph replay")
    return 0


if __name__ == "__main__":
    sys.exit(main())
