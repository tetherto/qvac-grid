"""Record SGLang query quantization and pooled top-k, retaining atomic spread."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from safetensors.torch import save_file
from sglang.kernels.ops.quantization.act_quant_triton import act_quant
from sglang.srt.layers.attention.dsa.kpool_fp8_index import topk_from_pooled_history_logits
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

pin = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
for rel in ["python/sglang/kernels/ops/quantization/act_quant_triton.py",
            "python/sglang/srt/layers/attention/dsa/kpool_fp8_index.py",
            "python/sglang/kernels/ops/attention/dsa/kpool_topk_transform.py",
            "python/sglang/kernels/jit/csrc/dsa/kpool_topk_transform.cuh",
            "python/sglang/kernels/ops/attention/dsv4/topk.py",
            "python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh"]:
    assert (source / rel).read_bytes() == subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:{rel}"])
torch.manual_seed(905311)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
tensors, records = {}, []
def save(prefix, name, t):
    tensors[prefix + name] = t.detach().cpu().contiguous().clone()

unaligned = os.environ.get("QVAC_GRID_TEST_DSA_INDEXER_SCOPE") == "unaligned2048"
for dtype in ([] if unaligned else [torch.bfloat16, torch.float16, torch.float32]):
    for rounded in [False, True]:
        for shape in [(1, 64, 128), (33, 32, 256)]:
            prefix = f"quant{len(records)}."
            x = torch.randn(shape, device="cuda", dtype=dtype)
            x.reshape(-1, shape[-1])[0].zero_()
            save(prefix, "meta", torch.tensor([128, int(rounded)]))
            for step in range(2):
                value = x if step == 0 else -x * 0.0625
                q, scale = act_quant(value, 128, "ue8m0" if rounded else None)
                save(prefix, f"step{step}.x", value)
                save(prefix, f"step{step}.q", q); save(prefix, f"step{step}.scale", scale)
            records.append(dict(kind="quant", shape=shape, dtype=str(dtype), rounded=rounded))
quant_count = len(records)

# Each case retains five reference calls per input, including raw order. Above
# the group budget, atomic output order is not stable, and tied scores at the
# cutoff are admitted in atomic order, so membership varies too. Where the
# five calls disagree on membership, the case also records how often each
# token was selected over TIE_RUNS calls (the five included); the replay
# accepts a selection inside that per-token envelope. Tie outcomes have a long
# tail, hence the run count.
TIE_RUNS = 20000
for k in ([2048] if unaligned else [128, 160, 192, 224, 256, 512, 2048]):
    for mode in (range(7, 12) if unaligned else range(7)):
        if not unaligned and k == 2048 and mode not in (2, 3, 5, 6): continue
        factor = [2, 4, 8, 16, 4, 4, 4, 2, 4, 8, 16, 4][mode]
        topk = k * factor
        lengths = torch.tensor([0, k-1, k, k+1, max(k+257, 8195//factor)], device="cuda", dtype=torch.int32)
        if mode in (0, 11): lengths = lengths.clamp_max(k)
        rows, cols = lengths.numel(), int(lengths.max().item()) + 19
        # Strided score/page rows and nonzero row starts exercise the actual ABI.
        storage_cols = ((cols+7+3)//4)*4 if mode in (2,3,5,6) else ((cols+7)//4)*4+1
        score = torch.randn((rows, storage_cols), device="cuda")[:, :cols]
        starts = torch.full((rows,), 7, device="cuda", dtype=torch.int32)
        if mode == 4: score.zero_()  # cutoff ties; do not impose native tie breaking
        seq = lengths * factor + torch.arange(rows, device="cuda", dtype=torch.int32) % factor
        table_width = int(seq.max().item()) + 1
        table = (torch.arange(3*table_width, device="cuda", dtype=torch.int32).reshape(3, -1).flip(1) + 256)
        row_index = torch.tensor([2, 0, 2, 1, 0], device="cuda", dtype=torch.int32)
        mapping = dict(row_starts=starts, seq_lens=seq, out_rows=rows+2)
        if mode in (0, 2, 4, 6): mapping.update(page_table=table, page_table_row_index=row_index)
        elif mode == 1: mapping["topk_offsets"] = torch.arange(rows, device="cuda", dtype=torch.int32).view(-1, 1) * 131072
        elif mode == 3: mapping.pop("seq_lens")
        if mode in (7, 11):
            mapping.update(page_table=(torch.arange(rows*table_width, device="cuda", dtype=torch.int32).reshape(rows, -1).flip(1) + 256))
        elif mode == 8:
            mapping["topk_offsets"] = torch.arange(rows, device="cuda", dtype=torch.int32) * 131072
        elif mode == 9:
            mapping.pop("seq_lens")
        if mode == 5:
            from sglang.srt.layers.attention.dsa.kpool_fp8_index import build_kpool_topk_v2_plan
            starts.zero_()
            mapping.pop("row_starts")
            # A full aligned score width selects the planned paged v2 door.
            score = score.contiguous()
            score = torch.nn.functional.pad(score, (0, (-score.shape[1]) % 4))
            mapping["topk_v2_plan"] = build_kpool_topk_v2_plan(lengths)
        prefix = f"topk{len(records)-quant_count}."
        save(prefix, "meta", torch.tensor([factor, topk, rows+2, 5, score.stride(0)]))
        save(prefix, "lengths", lengths)
        for name, t in mapping.items():
            if isinstance(t, torch.Tensor): save(prefix, name, t)
        for step in range(2):
            def score_copy(value):
                copy = torch.empty((rows, score.stride(0)), device="cuda")[:, :score.shape[1]]
                copy.copy_(value)
                return copy
            value = score_copy(score if step == 0 else -score)
            save(prefix, f"step{step}.score", value)
            refs = []
            for repeat in range(5):
                result = topk_from_pooled_history_logits(score_copy(value), lengths, factor, topk, **mapping)
                save(prefix, f"step{step}.ref{repeat}", result)
                refs.append(result)
            history = (lengths * factor).clamp(max=topk).tolist()
            budget_rows = [row for row in range(rows) if lengths[row] > k]
            membership = lambda r, row: torch.sort(r[row, :history[row]]).values
            if any(not torch.equal(membership(r, row), membership(refs[0], row)) for r in refs[1:] for row in budget_rows):
                size = 1 + max(int(t.max()) for t in mapping.values() if isinstance(t, torch.Tensor)) + int(lengths.max()) * factor
                counts = torch.zeros((rows, size), device="cuda", dtype=torch.int64)
                for run in range(TIE_RUNS):
                    result = refs[run] if run < 5 else topk_from_pooled_history_logits(score_copy(value), lengths, factor, topk, **mapping)
                    for row in budget_rows:
                        counts[row] += torch.bincount(result[row, :history[row]].long(), minlength=size)
                save(prefix, f"step{step}.counts", counts.int())
                save(prefix, f"step{step}.runs", torch.tensor([TIE_RUNS]))
        records.append(dict(kind="topk", group_topk=k, factor=factor, mode=mode, repeats=5))
file = out / "fixture.safetensors"
save_file(tensors, file)
(out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: file.name for k in tensors}})+"\n")
(out / "identity.json").write_text(json.dumps(dict(pin=pin, quant_count=quant_count, cases=records,
    sha256=hashlib.sha256(file.read_bytes()).hexdigest()), indent=2)+"\n")
print(f"PASS recorded {quant_count} quantization and {len(records)-quant_count} pooled top-k cases (5 upstream repeats per input)", flush=True)
