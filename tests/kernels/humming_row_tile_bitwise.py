#!/usr/bin/env python3
"""The row tile of a grouped expert GEMM does not change any output bit.

kernels/specs/humming_kernels.json may list measured tile configurations
(`tuning_overrides`) for a grouped expert GEMM. Such an entry is a pure
scheduling choice only if the kernel it selects computes the same bits as the
kernels the release heuristic would have picked, which differ in the row tile.
For every grouped entry of the shipped spec this runs the entry's
configuration and the same configuration with 8-, 16- and 32-row tiles on one
set of operands (random MXFP4 experts, the entry's activation type, evenly and
unevenly routed rows across its interval) and compares the outputs bit for bit.

Needs a CUDA device and the pinned humming-kernels release; exits 77 without.

  humming_row_tile_bitwise.py
"""
import copy
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "aot"))
import kernel_specs  # noqa: E402

try:
    import torch
    if not torch.cuda.is_available():
        raise ImportError("no CUDA device")
    from humming.config import ComputeConfig, GemmType, LayerConfig
    from humming.kernel.humming import HummingKernel
    from humming.schema import BaseWeightSchema, HummingInputSchema
    from humming.testing.data import generate_random_tensor
    from humming.testing.runner import KernelTestCase, KernelTestRunner
    from humming.transform import prepare_layer_config
except ImportError as error:
    print(f"QVAC_GRID_TEST_SKIPPED: {error}")
    sys.exit(77)

ROW_TILES = (8, 16, 32)


def routes(rows, experts, even, generator):
    if even:
        ids = torch.randint(0, experts, (rows,), generator=generator)
    else:  # a few popular experts, some never routed, as a decode batch routes
        weight = torch.arange(1, experts + 1, dtype=torch.float64).pow(-1.1)
        weight = weight[torch.randperm(experts, generator=generator)]
        ids = torch.multinomial(weight, rows, replacement=True, generator=generator)
    return ids.view(rows, 1).cuda()


def main():
    spec = json.loads((kernel_specs.directory() / "humming_kernels.json").read_text())
    entries = [entry for entry in spec.get("tuning_overrides", [])
               if entry["gemm_type"] == GemmType.GROUPED_CONTIGUOUS.value]
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    cases = mismatches = 0
    for entry in entries:
        if entry["b_dtype"] != "float4e2m1" or entry["a_dtype"] not in ("float8e4m3", "bfloat16"):
            raise SystemExit(f"no operands for override {entry['a_dtype']} x {entry['b_dtype']}")
        quantized = entry["a_dtype"] == "float8e4m3"
        weight_schema = BaseWeightSchema.from_config({"quant_method": "mxfp4"}).to_humming_schema(torch.bfloat16)
        inputs = HummingInputSchema(a_dtype="float8e4m3", input_scale_group_size=128) if quantized else HummingInputSchema()
        resolved = prepare_layer_config(
            shape_n=entry["shape_n"], shape_k=entry["shape_k"], weight_schema=weight_schema,
            input_schema=inputs.to_humming_schema(torch.bfloat16), num_experts=entry["num_experts"],
            pad_n_to_multiple=spec["pad_n_to_multiple"],
            pad_k_to_multiple=128 if quantized else spec["pad_k_to_multiple"],
            has_bias=False, torch_dtype=torch.bfloat16, device=device)
        layer = LayerConfig(**{field.name: getattr(resolved, field.name) for field in dataclasses.fields(LayerConfig)})
        compute = ComputeConfig(use_f16_accum=False, gemm_type=GemmType.GROUPED_CONTIGUOUS)
        runner = KernelTestRunner(KernelTestCase(name="row_tile", layer_config=layer, compute_config=compute, top_k=1))
        shape_k = runner.layer_config.shape_k - runner.layer_config.pad_shape_k
        generator = torch.Generator().manual_seed(11)
        for interval in entry["intervals"]:
            shipped = interval["tuning"]
            configs = [shipped]
            for rows_per_tile in ROW_TILES:
                if rows_per_tile == shipped["block_shape"][0]:
                    continue
                other = copy.deepcopy(shipped)
                other["block_shape"][0] = other["warp_shape"][0] = rows_per_tile
                configs.append(other)
            kernels = HummingKernel.prepare_kernels(
                runner.layer_config.to_str(), runner.compute_config.to_str(),
                [(0, 1 << 30, dict(config)) for config in configs], device=0).reshape(-1, 4)
            low, high = interval["min"] + 1, interval["max"]
            for rows in sorted({low, (low + high) // 2, high}):
                for even in (False, True):
                    for seed in range(2):
                        torch.manual_seed(1000 * rows + seed)
                        ids = routes(rows, layer.num_experts, even, generator)
                        x = generate_random_tensor(
                            (rows, shape_k), dtype=runner.layer_config.param_dtype, std_scale=1.0,
                            group_size=runner.layer_config.input_scale_group_size, device=0)
                        grouped, launch, _ = runner._prepare_problem(rows, x, ids, shipped["block_shape"][0])
                        _, a, scale, scale_2 = runner.prepare_inputs(grouped, None)
                        launch |= {"inputs": a, "input_scale": scale, "input_scale_2": scale_2}
                        outputs = []
                        for kernel in kernels:
                            out = runner._launch_kernel(rows, launch, kernel)
                            torch.cuda.synchronize()
                            outputs.append(out.contiguous().view(torch.int16).clone())
                        if not bool((outputs[0] != 0).any()):
                            raise SystemExit("the shipped configuration wrote no output")
                        for config, out in zip(configs[1:], outputs[1:]):
                            cases += 1
                            differ = int((out != outputs[0]).sum())
                            if differ:
                                mismatches += 1
                                print(f"MISMATCH N {entry['shape_n']} K {entry['shape_k']} rows {rows} "
                                      f"{'even' if even else 'uneven'} seed {seed}: row tile "
                                      f"{config['block_shape'][0]} against {shipped['block_shape'][0]}, "
                                      f"{differ} of {out.numel()} elements")
    print(f"humming_row_tile_bitwise: {len(entries)} grouped overrides, {cases} cases, {mismatches} mismatches")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
