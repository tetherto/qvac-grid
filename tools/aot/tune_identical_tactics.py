#!/usr/bin/env python3
"""Record GEMM tactics and package GEMM modules that are bit-identical to what
the server runs without them, and faster.

The package tuning table replays FlashInfer's autotuner: a GEMM whose
(op, hybrid bucket of M, N, K) has no recorded entry runs the fallback,
tactic -1 (for fp8_gemm cuBLASLt's first heuristic through bmm_fp8, for the
SM120 CUTLASS fp4_gemm the runner's default configuration). The
reference runs record no entries above the decode buckets, so prefill-sized
GEMMs run the fallback there and here.

For each listed shape and bucket this tool times every tactic, at the
bucket's largest M and inside a CUDA graph (as the server replays decode),
against the tactic the server runs today: the reference run's recorded
tactic, or the fallback when there is none. It takes the fastest tactic that
is at least --min-gain faster and whose output equals that reference tactic's
bit for bit at every M of the bucket (an fp8_gemm tactic indexes the
heuristic list cuBLASLt returns for the exact M, so each M is checked), on
Gaussian operands and on wide-range operands whose K sums cancel, which
expose a different accumulation order that BF16 rounding hides otherwise. Such
a tactic changes no output, only speed: upstream's autotuner times tactics
eagerly, so its pick can be slower in a graph (the CUTLASS StreamK tactics
zero a workspace before every launch). Chosen rows are marked "recorded_by";
a row that replaces a reference-run row keeps the recorded tactic as
"reference_tactic".

Unquantized BF16 linears run F.linear (cuBLAS's heuristic kernel) unless the
table's "bf16_gemm_modules" section names a package module for the exact
(M, N, K). For each --bf16 shape and each M of --bf16-rows the tool runs the
built module (--bf16-module ID=PATH) against F.linear over several operand
scales and records it where every output is bit-identical and the module is
at least --min-gain faster; it rewrites that module's rows for the listed
shapes.

Run with the build's Python environment (the FlashInfer release of the
recipes and LibTorch's cuBLASLt) on the target GPU:

  tune_identical_tactics.py --tuning kernels/packages/sm120/qwen3_5/tuning.json \\
      --fp8 16384:5120,8192:5120 --fp4 5120:17408 --buckets 512-4096 \\
      --bf16 96:5120,48:5120 --bf16-module \\
      bf16_sequential_k_gemm_6_512=build/aot/sm120/libqvac_grid_bf16_sequential_k_gemm_s6_kb512_sm120a.so

--fp8/--fp4/--bf16 list the rank-local N:K of the model's linears at every
tensor-parallel size the package serves. The tool then rewrites the table's
sha256 and size in the manifest.json next to it, if that lists the table.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

RECORDED_BY = "tools/aot/tune_identical_tactics.py"
RUNNERS = {"fp8_gemm": "CublasFp8GemmRunner", "fp4_gemm": "CutlassFp4GemmRunner"}
FP8_EXTRAS = ["torch.float8_e4m3fn", "torch.float8_e4m3fn", "torch.bfloat16"]
WORKSPACE_BYTES = 40 << 20  # FlashInfer's default; it bounds cuBLASLt's heuristic list


def hybrid_bucket(m):
    """FlashInfer's map_to_hybrid_bucket_uncapped (AutotuneTable::hybrid_bucket)."""
    if m <= 256:
        return 1 << max(m - 1, 0).bit_length()
    if m <= 2048:
        return -(-m // 256) * 256
    if m <= 4096:
        return -(-m // 512) * 512
    return 1 << (m - 1).bit_length()


def buckets_in(text):
    lo, _, hi = text.partition("-")
    lo, hi = int(lo), int(hi or lo)
    return sorted({hybrid_bucket(m) for m in range(lo, hi + 1)})


def bucket_range(bucket):
    lo = bucket
    while lo > 1 and hybrid_bucket(lo - 1) == bucket:
        lo -= 1
    return lo, bucket


def operand(shape, generator, device, wide, block=1):
    """Gaussian values, or with wide=True each block of `block` values scaled
    by 2^U(-8, 8): products then span many octaves and the K sum cancels, so
    a different accumulation order (split-K, StreamK, sliced-K) shows in the
    BF16 output, where Gaussian operands round most such differences away."""
    values = torch.randn(shape, device=device, generator=generator)
    if wide:
        rows, columns = shape
        exponents = torch.randint(-8, 9, (rows, -(-columns // block)), device=device, generator=generator)
        scales = torch.exp2(exponents.float())
        del exponents
        if columns % block == 0:  # in place: an LM head's [N, K] is gigabytes
            values.view(rows, -1, block).mul_(scales.unsqueeze(-1))
        else:
            values.mul_(scales.repeat_interleave(block, dim=1)[:, :columns])
    return values


class Fp8:
    op = "fp8_gemm"

    def __init__(self, device):
        from flashinfer.gemm import gemm_base
        self.runner = gemm_base.get_gemm_module().cublas_fp8_gemm_runner()
        self.device = device
        self.workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)

    def inputs(self, m, n, k, seed, wide=False):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        a = operand((m, k), generator, self.device, wide).mul_(2).clamp_(-448, 448).unsqueeze(0)
        w = operand((n, k), generator, self.device, wide).mul_(0.5).clamp_(-448, 448)
        out = torch.empty(1, m, n, dtype=torch.bfloat16, device=self.device)
        return [a.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn).t().unsqueeze(0),
                torch.tensor([0.02], device=self.device), torch.tensor([0.003], device=self.device),
                out, self.workspace]

    def tactics(self, inputs):
        return list(self.runner.get_valid_tactics(inputs, None))

    def run(self, inputs, tactic):
        self.runner(inputs=inputs, tactic=tactic)
        return inputs[4]


class Fp4:
    op = "fp4_gemm"

    def __init__(self, device):
        import flashinfer
        from flashinfer.gemm import gemm_base
        self.quantize = flashinfer.fp4_quantize
        self.runner = gemm_base.get_gemm_sm120_module_cutlass_fp4().cutlass_fp4_gemm_runner()
        self.device = device
        self.workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)

    def inputs(self, m, n, k, seed, wide=False):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        # NVFP4 scales each 16 values: wide operands vary the block scales.
        x = operand((m, k), generator, self.device, wide, 16).to(torch.bfloat16)
        w = operand((n, k), generator, self.device, wide, 16).mul_(0.05).to(torch.bfloat16)
        x_scale = (448 * 6 / x.abs().max().float()).to(torch.float32)
        w_scale = (448 * 6 / w.abs().max().float()).to(torch.float32)
        a, a_sf = self.quantize(x, x_scale)
        b, b_sf = self.quantize(w, w_scale)
        out = torch.empty(m, n, dtype=torch.bfloat16, device=self.device)
        return [a, b.T, a_sf, b_sf.T, (1.0 / (x_scale * w_scale)).reshape(1), None, out, None, None,
                self.workspace]

    def tactics(self, inputs):
        return list(self.runner.get_valid_tactics(inputs, None))

    def run(self, inputs, tactic):
        self.runner(inputs=inputs, tactic=tactic)
        return inputs[6]


class Bf16Module:
    op = "bf16_gemm"

    def __init__(self, spec, device):
        import tvm_ffi
        self.module_id, _, path = spec.partition("=")
        if not self.module_id or not path:
            raise SystemExit("--bf16-module takes ID=PATH (the tvm_ffi_modules.json id and the built library)")
        self.module = tvm_ffi.load_module(path)
        self.device = device

    def run(self, x, w, out):
        self.module.run(x, w, out)
        return out


def time_us(functions, iterations=24):
    """Mean time per call replayed in a CUDA graph (launch gaps and memset nodes
    included, as in the server's graphs), cycling through `functions` (one per
    operand copy) so weights come from DRAM, as each layer's do."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for function in functions[:3]:
            function()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    iterations = max(iterations, len(functions))
    with torch.cuda.graph(graph):
        for index in range(iterations):
            functions[index % len(functions)]()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(5):
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) * 1000 / iterations)
    return best


def output(gemm, inputs, tactic):
    out = gemm.run(inputs, tactic)
    out.fill_(float("nan"))
    return gemm.run(inputs, tactic).clone()


def tune(gemm, n, k, bucket, reference_tactic, args):
    lo, hi = bucket_range(bucket)
    seeds = ([gemm.inputs(hi, n, k, seed) for seed in range(args.seeds)] +
             [gemm.inputs(hi, n, k, 500 + seed, wide=True) for seed in range(2 * args.seeds)])
    references = [output(gemm, inputs, reference_tactic) for inputs in seeds]
    # Enough operand copies to exceed the L2 cache twice over.
    weight_bytes = n * k // (2 if gemm.op == "fp4_gemm" else 1)
    copies = [gemm.inputs(hi, n, k, 100 + i)
              for i in range(min(32, max(1, -(-(256 << 20) // weight_bytes))))]
    timed_run = lambda tactic: [lambda inputs=inputs: gemm.run(inputs, tactic) for inputs in copies]
    reference_us = time_us(timed_run(reference_tactic))
    timed = []
    for tactic in gemm.tactics(seeds[0]):
        if tactic == reference_tactic:
            continue
        try:
            same = all(torch.equal(output(gemm, inputs, tactic), reference)
                       for inputs, reference in zip(seeds, references))
            if same:
                timed.append((time_us(timed_run(tactic)), tactic))
        except Exception:  # noqa: BLE001 - a tactic this shape cannot run
            continue
    timed.sort()
    chosen, rejected = None, []
    for us, tactic in timed:
        if us > reference_us * (1 - args.min_gain):
            break
        mismatch = None
        for m in range(lo, hi + 1):
            for inputs in (gemm.inputs(m, n, k, 1000 + m), gemm.inputs(m, n, k, 2000 + m, wide=True)):
                if not torch.equal(output(gemm, inputs, tactic), output(gemm, inputs, reference_tactic)):
                    mismatch = m
                    break
            if mismatch is not None:
                break
        if mismatch is None:
            chosen = (us, tactic)
            break
        rejected.append({"tactic": tactic, "us": us, "first_mismatch_m": mismatch})
    text = f"{chosen[1]} {chosen[0]:.1f} us" if chosen else "none"
    print(f"{gemm.op} N={n} K={k} bucket {bucket} (M {lo}..{hi}): tactic {reference_tactic} "
          f"{reference_us:.1f} us; recorded {text}; rejected {rejected}", flush=True)
    return {"op": gemm.op, "n": n, "k": k, "m_bucket": bucket, "m_range": [lo, hi],
            "reference_tactic": reference_tactic, "reference_us": reference_us,
            "identical_at_bucket": [[t, us] for us, t in timed],
            "rejected": rejected, "tactic": chosen[1] if chosen else None,
            "us": chosen[0] if chosen else None}


def tune_bf16(gemm, n, k, m, args):
    """The module against F.linear at exactly M rows."""
    device = gemm.device
    identical, rejected = True, None
    for seed in range(12):
        generator = torch.Generator(device=device).manual_seed(seed)
        scale = (0.25, 1.0, 4.0, 16.0)[seed % 4]
        wide = seed >= 8
        x = (operand((m, k), generator, device, wide) * scale).to(torch.bfloat16)
        w = (operand((n, k), generator, device, wide) * 0.02).to(torch.bfloat16)
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
        try:
            same = torch.equal(gemm.run(x, w, out), torch.nn.functional.linear(x, w))
        except RuntimeError as error:  # a shape the module does not take
            same, rejected = False, str(error).splitlines()[-1]
        if not same:
            identical = False
            break
    reference_us = us = None
    if identical:
        # Enough weight copies to exceed the L2 cache twice over, as each layer's own weight.
        copies = [(torch.randn(n, k, device=device) * 0.02).to(torch.bfloat16)
                  for _ in range(min(64, max(1, -(-(256 << 20) // (n * k * 2)))))]
        x = torch.randn(m, k, device=device).to(torch.bfloat16)
        out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
        reference_us = time_us([lambda w=w: torch.nn.functional.linear(x, w) for w in copies])
        us = time_us([lambda w=w: gemm.run(x, w, out) for w in copies])
    recorded = identical and us <= reference_us * (1 - args.min_gain)
    timing = (f"F.linear {reference_us:.1f} us, module {us:.1f} us" if identical
              else f"rejected ({rejected})" if rejected else "not identical")
    print(f"bf16_gemm {gemm.module_id} N={n} K={k} M={m}: {timing}; "
          f"{'recorded' if recorded else 'not recorded'}", flush=True)
    return {"op": gemm.op, "module": gemm.module_id, "m": m, "n": n, "k": k, "identical": identical,
            "rejected": rejected, "reference_us": reference_us, "us": us, "recorded": recorded}


def refresh_manifest_record(tuning_path):
    """The package manifest verifies each data file's SHA-256 and size;
    refresh_package.py leaves data files the package directory holds alone."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import refresh_package
    path = Path(tuning_path)
    manifest = path.parent / "manifest.json"
    if not manifest.is_file():
        return
    text = manifest.read_text()
    record = next((r for r in json.loads(text).get("data_files", []) if r["file"] == path.name), None)
    if record is None:
        return
    digest, size = refresh_package.sha256_file(path), path.stat().st_size
    if (digest, size) != (record["sha256"], record["bytes"]):
        manifest.write_text(refresh_package.replace_record(
            text, path.name, dict(record, sha256=digest, bytes=size)))
        print(f"{manifest}: {path.name} record sha256 {digest[:12]}, {size} bytes", file=sys.stderr)


def stamped_table(tuning, gpu, cuda_version, cublas_version, flashinfer_version):
    tables = tuning["tables"] if "tables" in tuning else [tuning]
    found = []
    for table in tables:
        stamp = table.get("_metadata", {})
        wanted = {"gpu": gpu, "cuda_version": cuda_version, "cublas_version": cublas_version,
                  "flashinfer_version": flashinfer_version}
        if all(stamp.get(name, "*") in (value, "*") for name, value in wanted.items()) and "gpu" in stamp:
            found.append(table)
    if len(found) != 1:
        raise SystemExit(f"{len(found)} stamped tables match {gpu!r}, CUDA {cuda_version}, cuBLASLt "
                         f"{cublas_version}, FlashInfer {flashinfer_version}")
    return found[0]


def cublas_version():
    import ctypes
    torch.nn.functional.linear(torch.ones(2, 2, device="cuda"), torch.ones(2, 2, device="cuda"))
    path = next(line.split()[-1] for line in open("/proc/self/maps") if "libcublasLt.so" in line)
    library = ctypes.CDLL(path)
    values = [ctypes.c_int() for _ in range(3)]
    for index, value in enumerate(values):
        library.cublasLtGetProperty(index, ctypes.byref(value))
    return ".".join(str(value.value) for value in values)


def shapes(text):
    return [tuple(int(v) for v in shape.split(":")) for shape in text.split(",")] if text else []


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tuning", required=True)
    parser.add_argument("--fp8", default="", help="comma-separated rank-local N:K")
    parser.add_argument("--fp4", default="", help="comma-separated rank-local N:K")
    parser.add_argument("--bf16", default="", help="comma-separated rank-local N:K of BF16 linears")
    parser.add_argument("--bf16-module", help="ID=PATH of the built package BF16 GEMM module")
    parser.add_argument("--bf16-rows", default="1-8", help="M range to check the BF16 module at")
    parser.add_argument("--buckets", default="1-4096", help="M range whose hybrid buckets to tune")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--min-gain", type=float, default=0.03)
    parser.add_argument("--json", help="write the sweep report here")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import flashinfer
    device = torch.device("cuda", torch.cuda.current_device())
    gpu = torch.cuda.get_device_name(device)
    tuning = json.load(open(args.tuning))
    table = stamped_table(tuning, gpu, torch.version.cuda, cublas_version(), flashinfer.__version__)
    recorded = {(row["op"], row["m_bucket"], row["n"], row["k"]): row
                for row in table.get("flashinfer", []) if isinstance(row.get("tactic"), int)}
    reports = []
    for runner, listed in ((Fp8, shapes(args.fp8)), (Fp4, shapes(args.fp4))):
        gemm = runner(device) if listed else None
        for n, k in listed:
            for bucket in buckets_in(args.buckets):
                existing = recorded.get((gemm.op, bucket, n, k))
                # Compare with what the server runs without this tool's rows.
                reference = -1 if existing is None else existing.get("reference_tactic", existing["tactic"])
                report = tune(gemm, n, k, bucket, reference, args)
                report["reference_row"] = existing is not None
                reports.append(report)
    bf16_reports = []
    if shapes(args.bf16):
        if not args.bf16_module:
            raise SystemExit("--bf16 needs --bf16-module")
        module = Bf16Module(args.bf16_module, device)
        lo, _, hi = args.bf16_rows.partition("-")
        for n, k in shapes(args.bf16):
            for m in range(int(lo), int(hi or lo) + 1):
                bf16_reports.append(tune_bf16(module, n, k, m, args))
    if args.json:
        json.dump({"gpu": gpu, "results": reports, "bf16_gemm": bf16_reports}, open(args.json, "w"),
                  indent=1)
    if args.dry_run:
        return
    if bf16_reports:
        listed = {(r["module"], r["n"], r["k"]) for r in bf16_reports}
        kept = [row for row in table.get("bf16_gemm_modules", [])
                if (row["module"], row["n"], row["k"]) not in listed]
        chosen = [{"m": r["m"], "n": r["n"], "k": r["k"], "module": r["module"], "recorded_by": RECORDED_BY}
                  for r in bf16_reports if r["recorded"]]
        table["bf16_gemm_modules"] = sorted(kept + chosen, key=lambda row: (row["n"], row["k"], row["m"]))
        if not table["bf16_gemm_modules"]:
            del table["bf16_gemm_modules"]
    key = lambda row: (row["op"], row["m_bucket"], row["n"], row["k"])
    by_key = {key(r): r for r in reports}
    rows = []
    # Reference-run rows keep their place (restored if this tool replaced them before);
    # this tool's rows for new buckets follow, sorted.
    for row in table.get("flashinfer", []):
        report = by_key.get(key(row))
        if report is None or not isinstance(row.get("tactic"), int):
            rows.append(row)
            continue
        if row.get("recorded_by") == RECORDED_BY and "reference_tactic" not in row:
            continue  # a new-bucket row of an earlier run: re-added below if still chosen
        restored = {name: value for name, value in row.items()
                    if name not in ("recorded_by", "reference_tactic")}
        restored["tactic"] = row.get("reference_tactic", row["tactic"])
        if report["tactic"] is not None:
            restored.update(tactic=report["tactic"], reference_tactic=report["reference_tactic"],
                            recorded_by=RECORDED_BY)
        rows.append(restored)
    existing = {key(row) for row in rows}
    added = []
    for report in reports:
        if report["tactic"] is None or key(report) in existing:
            continue
        added.append({"op": report["op"], "runner": RUNNERS[report["op"]], "m_bucket": report["m_bucket"],
                      "n": report["n"], "k": report["k"], "tactic": report["tactic"],
                      "extras": FP8_EXTRAS if report["op"] == "fp8_gemm" else [],
                      "recorded_by": RECORDED_BY})
    added.sort(key=lambda row: (row["op"], row["n"], row["k"], row["m_bucket"]))
    rows += added
    table["flashinfer"] = rows
    with open(args.tuning, "w") as handle:
        json.dump(tuning, handle, indent=1)
        handle.write("\n")
    added = sum(1 for row in rows if row.get("recorded_by") == RECORDED_BY)
    modules = len(table.get("bf16_gemm_modules", []))
    print(f"{args.tuning}: {added} identical-tactic rows, {modules} BF16 GEMM module rows", file=sys.stderr)
    refresh_manifest_record(args.tuning)


if __name__ == "__main__":
    main()
