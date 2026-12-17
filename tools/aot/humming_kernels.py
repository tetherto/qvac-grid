#!/usr/bin/env python3
"""Compile the humming MoE kernels of one expert GEMM the way SGLang does.

The `--moe-runner-backend humming` path prepares each expert sublayer (w13, w2)
with the humming-kernels release: it converts the checkpoint schema, pads N to a
multiple of 256 and K to 128 (transform.prepare_layer_config), asks the
release's device heuristics for the tuning table of the indexed MoE GEMM
(tune.get_heuristics_config) and, on the first forward, compiles every interval
of that table with the release's NVRTC driver (HummingKernel.prepare_kernels).
The expert weights are laid out by the release's RepackWeightKernel
(transform.transform_humming_weight).

This tool runs exactly those release calls on the requesting GPU (the sidecar
sets CUDA_VISIBLE_DEVICES) and writes the cubins with what the server needs to
launch them. The only kernel choice made here is data: the spec's
`tuning_overrides` (configs measured for one expert GEMM on one device class)
replace the heuristic's intervals over the rows they list. The serving process loads the
cubins and launches them with the release's launcher logic
(src/layers/moe/humming_launcher.cpp); it runs no Python.

  humming_kernels.py compile --entry JSON --output DIR

entry: {"quant_method": "mxfp4", "sublayer": "w13" | "w2", "shape_n": N,
        "shape_k": K, "num_experts": E, "param_dtype": "bfloat16",
        "has_bias": false, "gemm_type": "indexed", "use_f16_accum": false}

prints one JSON line: the resolved layer, compute and tuning configuration
strings passed to ops.humming_gemm, the intervals of the tuning table
({"min", "max", "num_sms", "cubin", "symbol", "sha256"}), the repack kernel and
the layout flags of the weight transform.
"""

from __future__ import annotations

import kernel_specs

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
from pathlib import Path

SPEC = kernel_specs.directory() / "humming_kernels.json"
DISTRIBUTION = "humming-kernels"
SUBLAYERS = ("w13", "w2")


def pinned_version() -> str:
    return json.loads(SPEC.read_text())["humming_kernels_version"]


def spec_digest() -> str:
    """The spec's content (release, padding multiples, layouts) keys the cache."""
    return hashlib.sha256(SPEC.read_bytes()).hexdigest()


def check_release() -> str:
    try:
        version = importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(f"{DISTRIBUTION} is not installed in the sidecar's interpreter "
                           f"({sys.executable}); kernels/specs/humming_kernels.json pins "
                           f"{pinned_version()}") from error
    if version != pinned_version():
        raise RuntimeError(f"{DISTRIBUTION} {version} is installed, "
                           f"kernels/specs/humming_kernels.json pins {pinned_version()}")
    return version


def validate(entry: dict) -> None:
    spec = json.loads(SPEC.read_text())
    supported = {layout["quant_method"] for layout in spec["supported_layouts"]}
    if entry.get("quant_method") not in supported:
        raise ValueError(f"humming expert schema {entry.get('quant_method')!r} is not ported "
                         f"(supported: {sorted(supported)})")
    if entry.get("sublayer") not in SUBLAYERS:
        raise ValueError(f"humming sublayer must be one of {SUBLAYERS}")
    if entry.get("gemm_type") not in ("indexed", "grouped_contiguous"):
        raise ValueError("only the indexed humming MoE GEMM (upstream's default "
                         "SGLANG_HUMMING_MOE_GEMM_TYPE) is ported")
    if entry.get("param_dtype") != "bfloat16":
        raise ValueError("humming MoE requires bfloat16 activations here (float16 rescales "
                         "E8M0 weight scales, which is not ported)")
    for key in ("shape_n", "shape_k", "num_experts"):
        if not isinstance(entry.get(key), int) or entry[key] <= 0:
            raise ValueError(f"humming entry needs a positive integer {key}")


TUNING_KEYS = ("sm_version", "num_sms", "num_experts", "shape_n", "shape_k", "a_dtype", "b_dtype",
               "gemm_type")


def tuning_overrides(spec: dict, problem: dict) -> list[dict]:
    """The spec's measured intervals for this expert GEMM on this device class.

    `tuning_overrides` entries name the problem they were measured on (every
    key in TUNING_KEYS, padded N and K) and list {"min", "max", "tuning"}
    row intervals; an entry applies only when every key matches."""
    matches = [entry for entry in spec.get("tuning_overrides", [])
               if all(entry.get(key) == problem[key] for key in TUNING_KEYS)]
    if len(matches) > 1:
        raise ValueError(f"humming spec lists {len(matches)} tuning overrides for {problem}")
    if not matches:
        return []
    intervals = matches[0]["intervals"]
    for interval in intervals:
        if not 0 <= interval["min"] < interval["max"] or not isinstance(interval.get("tuning"), dict):
            raise ValueError(f"humming tuning override interval {interval} is malformed")
    ordered = sorted(intervals, key=lambda interval: interval["min"])
    if any(a["max"] > b["min"] for a, b in zip(ordered, ordered[1:])):
        raise ValueError(f"humming tuning override intervals overlap: {intervals}")
    return ordered


def splice_tuning(table: list, overrides: list[dict], indexed: bool, use_f16_accum: bool) -> list:
    """The release's interval table with the override intervals cut in.

    Rows outside every override keep the release heuristic's kernel. An
    override config gets the release's own post-processing for the indexed
    GEMM (tune._disable_indexed_input_scale_tma) and the compute config's
    accumulator flag, as the heuristic's entries do."""
    if not overrides:
        return table
    cuts = sorted({int(b) for lo, hi, _ in table for b in (lo, hi)} |
                  {int(b) for o in overrides for b in (o["min"], o["max"])})
    spliced: list = []
    for lo, hi in zip(cuts, cuts[1:]):
        config = next((o["tuning"] for o in overrides if o["min"] <= lo and hi <= o["max"]), None)
        if config is None:
            config = next(c for a, b, c in table if a <= lo and hi <= b)
        else:
            config = dict(config, use_f16_accum=use_f16_accum)
            if indexed:
                config.update(use_tma_a=False, use_tma_c=False, use_tma_as=False, use_tma_as2=False)
        if spliced and spliced[-1][1] == lo and spliced[-1][2] == config:
            spliced[-1][1] = hi
        else:
            spliced.append([lo, hi, config])
    return spliced


def use_whole_k_for_short_projection(table, entry, shape_k, fits_two=None):
    """Keep an indexed W4A8 down tile on one CTA when K fits its load pipeline."""
    if (entry["sublayer"] != "w2" or entry["gemm_type"] != "indexed"
            or entry.get("activation_bits", 8) != 8):
        return table
    result = []
    for lower, upper, config in table:
        tile_k = config["block_shape"][2]
        if shape_k <= tile_k * config["num_stages"]:
            config = dict(config, use_stream_k=False)
            if (fits_two is not None and config.get("num_ctas_per_sm", 1) == 1
                    and fits_two(config, lower + 1)):
                config["num_ctas_per_sm"] = 2
        result.append([lower, upper, config])
    return result


def use_whole_gate_tiles(table, entry, shape_n, num_sms, estimate_m_tiles):
    """Keep complete indexed gate tiles when the expected tiles fill a CTA wave."""
    if (entry["sublayer"] != "w13" or entry["gemm_type"] != "indexed"
            or entry.get("activation_bits", 8) != 8):
        return table
    result = []
    for lower, upper, config in table:
        if not config.get("use_stream_k"):
            result.append([lower, upper, config])
            continue
        tile_m, tile_n, _ = config["block_shape"]
        n_tiles = (shape_n + tile_n - 1) // tile_n
        wave = num_sms * config.get("num_ctas_per_sm", 1)
        needed = (wave + n_tiles - 1) // n_tiles

        # Beyond this bound even a single hot expert supplies enough M tiles.
        # Below it, use the release's per-expert padding estimate. Inspect
        # powers of two so one shape's sampled route histogram cannot create
        # a narrow interval around a particular batch size.
        guaranteed = (needed - 1) * tile_m + 1
        rows = 1
        while rows < guaranteed and estimate_m_tiles(rows, tile_m) < needed:
            rows *= 2
        boundary = min(rows, guaranteed) - 1
        if lower < boundary:
            result.append([lower, min(upper, boundary), config])
        if upper > boundary:
            result.append([max(lower, boundary), upper, dict(config, use_stream_k=False)])
    return result


def use_whole_grouped_tiles(table, entry, shape_n, num_sms):
    """Avoid split reductions when the local row estimate supplies a full wave."""
    if entry["gemm_type"] != "grouped_contiguous" or entry.get("activation_bits", 8) != 8:
        return table
    result = []
    for lower, upper, config in table:
        tile_m, tile_n, _ = config["block_shape"]
        n_tiles = (shape_n + tile_n - 1) // tile_n
        wave = num_sms * config.get("num_ctas_per_sm", 1)
        m_tiles = (wave + n_tiles - 1) // n_tiles
        # Intervals are (lower, upper]. Even a single expert has this many
        # tiles at the estimated local M. Actual local load can vary by rank.
        boundary = (m_tiles - 1) * tile_m
        if not config.get("use_stream_k") or upper <= boundary:
            result.append([lower, upper, config])
            continue
        if lower < boundary:
            result.append([lower, boundary, config])
        result.append([max(lower, boundary), upper, dict(config, use_stream_k=False)])
    return result


def use_resident_down_tiles(table, entry, shape_n, shape_k, num_sms, capacity):
    """Fill additional resident slots only when the output has enough whole tiles."""
    if (entry["sublayer"] != "w2" or entry["gemm_type"] != "indexed"
            or entry.get("activation_bits", 8) != 8):
        return table
    result = []
    for lower, upper, config in table:
        tile_m, tile_n, tile_k = config["block_shape"]
        current = config.get("num_ctas_per_sm", 1)
        if config.get("use_stream_k") or shape_k > tile_k * config["num_stages"]:
            result.append([lower, upper, config])
            continue
        limit = capacity(config, lower + 1)
        n_tiles = (shape_n + tile_n - 1) // tile_n
        selected = config
        for blocks in range(current + 1, limit + 1):
            # Even if every route selects a single expert, each extra
            # resident wave has this many independent M by N tiles.
            needed_m_tiles = (num_sms * blocks + n_tiles - 1) // n_tiles
            boundary = (needed_m_tiles - 1) * tile_m
            if upper <= boundary:
                break
            if lower < boundary:
                result.append([lower, boundary, selected])
                lower = boundary
            selected = dict(config, num_ctas_per_sm=blocks)
        result.append([lower, upper, selected])
    return result


def resident_tile_capacity(config, shape_m, layer, hardware):
    from humming.config import GemmType
    from humming.tune.candidate import ScheduleCandidate, TuningProblem, analyze_candidate

    # Indexed postprocessing disables TMA on individual operands. Humming's
    # candidate analyzer describes that same schedule through its use_tma flag.
    per_operand_tma = ("use_tma_a", "use_tma_as", "use_tma_as2")
    if config.get("use_tma") or any(config.get(key) for key in per_operand_tma):
        return 0
    candidate_config = {key: value for key, value in config.items() if key not in per_operand_tma}
    candidate_config["num_ctas_per_sm"] = 1
    try:
        candidate = ScheduleCandidate.from_config("short_k_residency", candidate_config)
    except ValueError:
        # Keep schedules with options that the pinned analyzer cannot model.
        return 0
    problem = TuningProblem(layer, shape_m, GemmType.INDEXED, hardware,
                            use_f16_accum=candidate.use_f16_accum)
    analysis = analyze_candidate(problem, candidate)
    return analysis.thread_smem_cta_limit if analysis.legal else 0


def limit_spilling_down_tiles(table, release, entry, shape_k, local_bytes):
    """Retain the original block count if extra residency increases thread-local storage."""
    if (entry["sublayer"] != "w2" or entry["gemm_type"] != "indexed"
            or entry.get("activation_bits", 8) != 8):
        return table
    result = []
    for lower, upper, config in table:
        original = next(base for lo, hi, base in release if lo <= lower and upper <= hi)
        original_blocks = original.get("num_ctas_per_sm", 1)
        if (config.get("num_ctas_per_sm", 1) > original_blocks
                and not config.get("use_stream_k")
                and shape_k <= config["block_shape"][2] * config["num_stages"]):
            local = local_bytes(config)
            if local:
                base = dict(config, num_ctas_per_sm=original_blocks)
                if local > local_bytes(base):
                    config = base
        result.append([lower, upper, config])
    return result


def compiled_local_bytes(cubin):
    from cuda.bindings import driver
    from humming.utils.cubin import get_cubin_kernel_names

    def checked(result):
        status, *values = result
        if status != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Humming cubin resource query failed for {cubin}: {status}")
        return values

    module, = checked(driver.cuModuleLoad(os.fsencode(cubin)))
    try:
        symbol, = [name for name in get_cubin_kernel_names(cubin) if "humming" in name]
        function, = checked(driver.cuModuleGetFunction(module, symbol.encode()))
        attribute = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        size, = checked(driver.cuFuncGetAttribute(attribute, function))
        return size
    finally:
        checked(driver.cuModuleUnload(module))


def file_record(path: Path) -> dict:
    return {"cubin": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def compile_entry(entry: dict, output: Path) -> dict:
    validate(entry)
    version = check_release()
    spec = json.loads(SPEC.read_text())

    import torch
    from humming import dtypes
    from humming.config import GemmType, WeightScale2Type, WeightScaleType
    from humming.device import current_device
    from humming.kernel.humming import HummingKernel
    from humming.kernel.repack_weight import RepackWeightKernel
    from humming.layer import HummingLayerMeta
    from humming.schema import BaseWeightSchema, HummingInputSchema
    from humming.transform import prepare_layer_config
    from humming.tune import get_heuristics_config
    from humming.utils.cubin import get_cubin_kernel_names

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    param_dtype = getattr(torch, entry["param_dtype"])

    # prepare_humming_moe_layer / _prepare_humming_moe_sublayer: the checkpoint
    # schema converted to humming's standard one, the default input schema
    # (SGLANG_HUMMING_INPUT_QUANT_CONFIG unset: no input quantization).
    nvfp4 = entry["quant_method"] == "nvfp4"
    checkpoint = {"quant_method": "modelopt", "quant_algo": "nvfp4"} if nvfp4 else {"quant_method": entry["quant_method"]}
    weight_schema = BaseWeightSchema.from_config(checkpoint)
    weight_schema = weight_schema.to_humming_schema(param_dtype)
    if entry.get("channel_global"):
        if not nvfp4 or entry["sublayer"] != "w13":
            raise ValueError("channel globals require stacked NVFP4 gate and up projections")
        weight_schema.weight_scale_2_type = WeightScale2Type.CHANNEL
    quantized = entry.get("activation_bits", 8) == 8
    if entry.get("activation_bits", 8) not in (8, 16) or (nvfp4 and quantized):
        raise ValueError("NVFP4 Humming requires BF16 activations")
    schema = HummingInputSchema(a_dtype="float8e4m3", input_scale_group_size=128) if quantized else HummingInputSchema()
    input_schema = schema.to_humming_schema(param_dtype)
    config = prepare_layer_config(
        shape_n=entry["shape_n"], shape_k=entry["shape_k"], weight_schema=weight_schema,
        input_schema=input_schema, num_experts=entry["num_experts"],
        pad_n_to_multiple=spec["pad_n_to_multiple"], pad_k_to_multiple=128 if quantized else spec["pad_k_to_multiple"],
        has_bias=bool(entry.get("has_bias", False)), torch_dtype=param_dtype, device=device)
    meta = HummingLayerMeta.from_layer_config(config, entry["sublayer"])

    # The weight transform the native loader implements (transform_humming_tensors
    # for this layout). Anything else the release resolves is rejected here.
    unsupported = [name for name in ("use_int_weight_scale",
                                     "use_ldmatrix_dequant", "use_raw_weight", "use_flat_weight",
                                     "use_block_scaled_mma",
                                     "use_native_dequant", "has_zero_point", "has_bias",
                                     "should_apply_bs_on_c")
                   if bool(getattr(meta, name))]
    if meta.weight_scale_type != WeightScaleType.GROUP:
        unsupported.append(f"weight_scale_type={meta.weight_scale_type}")
    expected_secondary = WeightScale2Type.TENSOR if quantized else weight_schema.weight_scale_2_type
    if meta.weight_scale_2_type != expected_secondary:
        unsupported.append(f"weight_scale_2_type={meta.weight_scale_2_type}")
    if any(bool(flag) != quantized for flag in (meta.input_quant_mode.should_quantize, meta.use_fused_e8m0_scale, meta.use_packed_k_layout)):
        unsupported.append(f"input_quant_mode={meta.input_quant_mode.value}")
    if current_device.is_ppu:
        unsupported.append("PPU device")
    if meta.c_dtype != dtypes.bfloat16 or meta.bs_dtype != (dtypes.float8e4m3 if nvfp4 else dtypes.float8e8m0):
        unsupported.append(f"c_dtype={meta.c_dtype} bs_dtype={meta.bs_dtype}")
    if unsupported:
        raise ValueError("humming resolved a weight layout the native transform does not "
                         "implement: " + ", ".join(unsupported))

    # HummingRunnerCore.get_humming_gemm_configs and _prepare_indexed_gemm_kwargs.
    gemm_type = GemmType(entry["gemm_type"])
    use_f16_accum = bool(entry.get("use_f16_accum", False))
    compute_config = {"use_f16_accum": use_f16_accum, "gemm_type": gemm_type.value}
    tuning = get_heuristics_config(layer_config=meta, use_f16_accum=use_f16_accum,
                                   use_batch_invariant=False, use_m_major_input_scale=False,
                                   gemm_type=gemm_type, device=device)
    # Measured interval configs for this problem on this device class
    # (kernels/specs/humming_kernels.json tuning_overrides) replace the
    # heuristic's over the rows they cover; everything else stays the release's.
    problem = dict(sm_version=int(meta.sm_version), num_sms=int(current_device.sm_count),
                   num_experts=int(meta.num_experts), shape_n=int(meta.shape_n),
                   shape_k=int(meta.shape_k), a_dtype=str(meta.a_dtype),
                   b_dtype=str(meta.b_dtype), gemm_type=gemm_type.value)
    overrides = [] if nvfp4 else tuning_overrides(spec, problem)
    from humming.tune.candidate import DeviceProfile
    properties = torch.cuda.get_device_properties(device)
    hardware = DeviceProfile(
        name=current_device.name, sm_version=int(meta.sm_version), num_sms=current_device.sm_count,
        max_smem_size=current_device.max_smem_size, max_smem_per_sm=properties.shared_memory_per_multiprocessor,
        max_threads_per_sm=current_device.max_threads_per_sm, max_registers_per_sm=current_device.max_registers_per_sm,
    )
    release_tuning = tuning
    tuning = use_whole_k_for_short_projection(
        tuning, entry, int(meta.shape_k),
        lambda config, shape_m: resident_tile_capacity(config, shape_m, meta, hardware) >= 2)
    tuning = use_resident_down_tiles(
        tuning, entry, int(meta.shape_n), int(meta.shape_k), hardware.num_sms,
        lambda config, shape_m: resident_tile_capacity(config, shape_m, meta, hardware))
    from humming.tune.base import DeviceHeuristics
    tuning = use_whole_gate_tiles(
        tuning, entry, int(meta.shape_n), hardware.num_sms,
        lambda rows, tile_m: DeviceHeuristics.estimate_num_blocks_m(meta, rows, tile_m, gemm_type))
    tuning = use_whole_grouped_tiles(tuning, entry, int(meta.shape_n), hardware.num_sms)
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def local_storage(config_json):
        _, _, kernel_id, _ = HummingKernel.prepare_kernels(
            meta.to_str(), json.dumps(compute_config), config_json, device).tolist()
        return compiled_local_bytes(HummingKernel._id2kernel[kernel_id].kernel_filename)

    tuning = limit_spilling_down_tiles(tuning, release_tuning, entry, int(meta.shape_k),
                                      lambda config: local_storage(json.dumps(config, sort_keys=True)))
    tuning = splice_tuning([list(interval) for interval in tuning], overrides,
                           gemm_type == GemmType.INDEXED, use_f16_accum)
    layer_config_str = meta.to_str()
    compute_config_str = json.dumps(compute_config)
    tuning_config_str = json.dumps(tuning)
    configs = HummingKernel.prepare_kernels(layer_config_str, compute_config_str,
                                            tuning_config_str, 0).tolist()
    if len(configs) % 4:
        raise RuntimeError(f"humming returned {len(configs)} config words, not intervals of 4")

    output.mkdir(parents=True, exist_ok=True)
    intervals = []
    for index in range(0, len(configs), 4):
        lower, upper, kernel_id, num_sms = configs[index:index + 4]
        kernel = HummingKernel._id2kernel[kernel_id]
        target = output / f"humming_{entry['sublayer']}_{index // 4}.cubin"
        shutil.copyfile(kernel.kernel_filename, target)
        names = [name for name in get_cubin_kernel_names(target) if "humming" in name]
        if len(names) != 1:
            raise RuntimeError(f"{kernel.kernel_filename}: expected one humming kernel, got {names}")
        tuning_entry = tuning[index // 4][2] if isinstance(tuning, list) else tuning
        intervals.append(dict(file_record(target), min=int(lower), max=int(upper),
                              num_sms=int(num_sms), symbol=names[0], tuning=tuning_entry))

    # transform_humming_weight's general path for this layout.
    repack = dict(weight_bits=meta.b_dtype.num_bits, activation_bits=meta.a_dtype.num_bits,
                  is_weight_packed=True, should_preprocess_for_int2fp=False,
                  should_preprocess_with_zp=False, use_fused_e8m0_scale=quantized, group_size_zp=0,
                  use_packed_k_layout=quantized, use_native_dequant=False)
    with torch.cuda.device(0):
        repack_kernel = RepackWeightKernel(**repack)
    repack_target = output / "repack_weight.cubin"
    shutil.copyfile(repack_kernel.kernel_filename, repack_target)
    repack_names = [name for name in get_cubin_kernel_names(repack_target)
                    if RepackWeightKernel.name in name]
    if len(repack_names) != 1:
        raise RuntimeError(f"repack cubin: expected one {RepackWeightKernel.name}, "
                           f"got {repack_names}")

    extras = {}
    if quantized:
        from humming.config import ProcessInputProblemConfig
        from humming.kernel.process_input import ProcessInputKernel
        from humming.tune.process_input import get_process_input_tuning_intervals
        input_options = {}
        if entry["sublayer"] == "w13" and entry["gemm_type"] == "grouped_contiguous":
            input_options = dict(layout="scatter", scatter_width=int(entry["input_top_k"]))
        elif entry["sublayer"] == "w2" and entry["fuse_down"]:
            # Round to BF16 after SiLU and again after the gate/up multiply, as
            # the unfused act_and_mul_kernel does.
            gate, up = "a", "b"
            if entry["input_limit"] is not None:
                limit = float(entry["input_limit"]).hex() + "f"
                gate, up = f"fminf(a,{limit})", f"fmaxf(fminf(b,{limit}),-{limit})"
            expr = ("[](float a, float b) { const float g=" + gate + "; const float u=" + up +
                    "; const float act=__bfloat162float(__float2bfloat16_rn(g*(1.f/(1.f+expf(-g)))));"
                    "return __bfloat162float(__float2bfloat16_rn(act*u)); }(a,b)")
            input_options = dict(activation_type="binary_split",activation_impl=expr)
        problem = ProcessInputProblemConfig(**input_options,input_dtype=dtypes.bfloat16, hidden_size=int(meta.shape_k),
            quant_mode=meta.input_quant_mode, quant_dtype=meta.a_dtype, quant_group_size=128,group_scale_dtype=meta.as_dtype)
        quant_intervals=[]
        for i,(lo,hi,tuning) in enumerate(get_process_input_tuning_intervals(problem,False)):
            assert not tuning.two_stage
            kernel=ProcessInputKernel(**(problem.to_dict() | tuning.to_dict()))
            dest=output/f'quant_input_{i}.cubin'
            shutil.copyfile(kernel.kernel_filename,dest)
            quant_intervals.append(dict(file_record(dest),symbol=kernel.kernel_name,lo=int(lo),hi=int(hi),
                threads=tuning.threads,tokens=tuning.tokens_per_block,cols=tuning.columns_per_task,tile=tuning.use_tile_partition,separate=tuning.separate_outputs))
        from humming.kernel.process_mxfp4 import ProcessMxfp4W4A8Kernel
        preprocess = ProcessMxfp4W4A8Kernel()
        preprocess_target = output / 'process_mxfp4.cubin'
        shutil.copyfile(preprocess.kernel_filename, preprocess_target)
        symbol, = [x for x in get_cubin_kernel_names(preprocess_target) if preprocess.name in x]
        extras = dict(quant_intervals=quant_intervals, process_mxfp4=dict(file_record(preprocess_target), symbol=symbol))
    return {
        **extras,
        "humming_kernels": version,
        "sm_version": int(meta.sm_version),
        "sublayer": entry["sublayer"],
        "layer_config": layer_config_str,
        "compute_config": compute_config_str,
        "tuning_config": tuning_config_str,
        "shape_n": int(meta.shape_n), "shape_k": int(meta.shape_k),
        "pad_shape_n": int(meta.pad_shape_n), "pad_shape_k": int(meta.pad_shape_k),
        "num_experts": int(meta.num_experts),
        "tuning_overrides": [[int(o["min"]), int(o["max"])] for o in overrides],
        "weight_bits": int(meta.b_dtype.num_bits), "activation_bits": int(meta.a_dtype.num_bits),
        "weight_scale_group_size": int(meta.weight_scale_group_size),
        "intervals": intervals,
        "repack": dict(file_record(repack_target), symbol=repack_names[0], interleave_mode=2 if quantized else 3,
                       template=repack),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("compile")
    one.add_argument("--entry", required=True)
    one.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reply = compile_entry(json.loads(args.entry), args.output)
    print(json.dumps(reply), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
