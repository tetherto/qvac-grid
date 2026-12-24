#!/usr/bin/env python3
"""Package templates (kernels/packages) against the kernel specs.

A build produces only what kernels/specs and the fixed-source CMake projects
describe, and tools/aot/build_package.py packages only what a template lists,
so the two must agree:

* every kernel record of a template names a file the build produces for its
  target: a tvm-ffi module of a tvm_ffi_modules.json entry of that package, a
  c10_libraries.json library, or a fixed output of
  cmake/QvacGridAotKernels.cmake (FlashMLA);
* every spec entry of a package and target is listed by its template, so
  drift in either direction fails here.

Both are checked for every target on the template a build packages from: a
template at the pinned SGLang commit as committed, any other as
tools/aot/target_profile.py prepares it for the pinned commit, against the
specs that preparation writes. Further:

* each template's manifest target matches its directory, and its recorded
  data files match their records;
* every tvm-ffi record lists the functions its spec entry wraps;
* every record uses the provenance schema build_package.py writes.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "kernels" / "specs"
TEMPLATES = ROOT / "kernels" / "packages"
sys.path.insert(0, str(ROOT / "tools" / "aot"))
import assemble_package  # noqa: E402
import build_package  # noqa: E402
import flashinfer_runtime  # noqa: E402
import target_profile  # noqa: E402

PROFILE = SPECS / "targets" / "production.json"


def fixed_outputs() -> set[str]:
    """Outputs of the fixed-source CMake projects named literally in
    cmake/QvacGridAotKernels.cmake (common_ops is a c10_libraries entry)."""
    text = (ROOT / "cmake" / "QvacGridAotKernels.cmake").read_text()
    return set(re.findall(r'BUILD_BYPRODUCTS "\$\{QVAC_GRID_AOT_OUTPUT_DIR\}/([^"$]+)"', text))


def buildable(target: str, specs: Path = SPECS) -> set[str]:
    """Every file a build for target produces, whichever package uses it."""
    arch_tag = f"{target}a"
    files = set()
    for entry in json.loads((specs / "tvm_ffi_modules.json").read_text())["modules"]:
        if target in entry["targets"]:
            files.add(f"{entry['output']}_{arch_tag}.so")
    for entry in json.loads((specs / "c10_libraries.json").read_text())["libraries"]:
        if target in entry["targets"]:
            files.add(entry["output"].format(arch_tag=arch_tag))

    files |= {name for name in fixed_outputs() if f"flashmla_{target}_" in name}
    return files


def templates() -> list[Path]:
    return sorted(p.parent for p in TEMPLATES.glob("*/*/manifest.json"))


def at_pin(manifest) -> bool:
    """Templates built from an older SGLang commit are not checked against the
    current specs: their original recipes are no longer in the repository."""
    return manifest["upstream_sglang_commit"] == assemble_package.PINNED_COMMIT


def spec_files(package: str, target: str, specs: Path, abi_family: str | None = None) -> set[str]:
    """Files the specs in `specs` assign to package and target."""
    with patch.object(assemble_package, "SPECS", specs):
        items = assemble_package.collect(package, target, f"{target}a")
    return {name for name, fields in items
            if abi_family is None or fields["abi_family"] == abi_family}


class PackageTemplates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The template and specs each build packages from, by template.
        cls._scratch = tempfile.TemporaryDirectory()
        scratch = Path(cls._scratch.name)
        cls.build = {}
        prepared = scratch / "specs"
        flashinfer_spec = flashinfer_runtime.SPEC
        try:
            for template in templates():
                target = template.parent.name
                manifest = json.loads((template / "manifest.json").read_text())
                if at_pin(manifest):
                    cls.build[template] = manifest, SPECS
                    continue
                destination = scratch / "packages" / target
                if not destination.exists():
                    if not prepared.exists():
                        target_profile.materialize(PROFILE, prepared)
                    target_profile.packages(PROFILE, prepared, target, destination)
                cls.build[template] = (json.loads(
                    (destination / template.name / "manifest.json").read_text()), prepared)
        finally:
            flashinfer_runtime.SPEC = flashinfer_spec

    @classmethod
    def tearDownClass(cls):
        cls._scratch.cleanup()

    def test_preparation_targets_the_pinned_commit(self):
        self.assertEqual(json.loads(PROFILE.read_text())["upstream_revision"],
                         assemble_package.PINNED_COMMIT)
        for template, (manifest, _) in self.build.items():
            self.assertEqual(manifest["upstream_sglang_commit"], assemble_package.PINNED_COMMIT,
                             str(template))

    def test_sm120_qwen_package_tp_contract(self):
        # These runtime-shaped modules already declare TP independence in
        # the specs; retain that capability in the shipped template too.
        manifest = json.loads((TEMPLATES / "sm120/qwen3_5/manifest.json").read_text())
        built = dict(assemble_package.collect("qwen3_5", "sm120", "sm120a"))
        operations = {row["semantic_operation"] for row in manifest["kernels"]}
        self.assertTrue({"kvcache_512_512_32_true",
                         "sm120_fp8_gemv_7168_5120_1_1_8_true",
                         "sm120_fp8_gemv_8192_5120_2_1_8_true",
                         "sm120_fp8_gemv_5120_3072_1_1_8_true"} <= operations)
        for row in manifest["kernels"]:
            expected = built[row["file"]]["selectors"].get("tp_independent")
            self.assertEqual(expected, "true", row["file"])
            self.assertEqual(row["selectors"].get("tp_independent"), expected,
                             row["file"])

    def test_dflash_draft_modules_ship_with_their_targets(self):
        # The shared DFlash2 draft's KV store and activation are listed for
        # every package whose target serves an external DFLASH draft.
        for package in ("sm90/qwen3_5", "sm90/glm5_next"):
            manifest = json.loads((TEMPLATES / package / "manifest.json").read_text())
            operations = {row["semantic_operation"] for row in manifest["kernels"]}
            self.assertTrue({"kvcache_512_512_32_true", "activation_bf16_t_true"} <= operations, package)

    def test_sm90_glm_package_tp8_contract(self):
        # The same runtime-shaped kernels serve TP4 and TP8. A stale TP4-only
        # selector must not prevent startup before kernel selection runs.
        manifest = json.loads((TEMPLATES / "sm90/glm5_next/manifest.json").read_text())
        for row in manifest["kernels"]:
            self.assertEqual(row["selectors"].get("tp_independent"), "true", row["file"])
        tuning = json.loads((TEMPLATES / "sm90/glm5_next/tuning.json").read_text())
        keys = [(r["kernel"], tuple(r["key"])) for r in tuning["triton"]]
        self.assertEqual(len(keys), len(set(keys)), "ambiguous Triton tuning key")
        # GLM's 64 KDA heads shard to eight per rank at TP8. Both small
        # fused grids and large unfused prefills need the tuned choices.
        required = {
            ("kda_gate_chunk_cumsum_vector_kernel", (8, 128, 64, 1, 1)),
            ("chunk_kda_fwd_kernel_inter_solve_fused", (8, 128, 16, 128, 1, 1)),
            ("chunk_kda_fwd_kernel_inter_solve_fused", (8, 128, 16, 0, 0, 0)),
            ("_recompute_w_u_fwd_kernel", (8, 128, 128, 64, 1)),
        }
        self.assertTrue(required <= set(keys), "missing TP8 rank-local KDA tuning")
        self.assertTrue(any(r["num_experts"] == 289 and
                            r["intermediate_size_per_partition"] == 256 and
                            r["dtype"] == "bfloat16"
                            for r in tuning["unquantized_moe"]),
                        "missing TP8 NEXTN MoE configuration")

    def test_sm90_glm_unfused_nextn_moe_contract(self):
        # The GLM draft wrapper does not use shared-expert fusion.
        # All packaged TP partitions need both fused primitive replay and
        # the unfused served layout; empty maps select the default heuristics.
        tuning = json.loads((TEMPLATES / "sm90/glm5_next/tuning.json").read_text())
        rows = tuning["unquantized_moe"]
        keys = [(r["num_experts"], r["intermediate_size_per_partition"], r["dtype"])
                for r in rows]
        self.assertEqual(len(keys), len(set(keys)))
        for experts in (288, 289):
            for partition in (256, 512, 1024, 2048):
                self.assertIn((experts, partition, "bfloat16"), keys)
        for ep in (4, 8):
            self.assertIn((288 // ep, 2048, "bfloat16"), keys)

    def test_sm103_deepseek_v41_package_contract(self):
        for tp in (4, 8):
            with self.subTest(tp=tp):
                self.check_sm103_deepseek_v41_package(tp)

    def check_sm103_deepseek_v41_package(self, tp):
        package = TEMPLATES / f"sm103/deepseek_v41_tp{tp}"
        manifest = json.loads((package / "manifest.json").read_text())
        self.assertEqual(manifest["architectures"], ["DeepseekV41ForCausalLM"])
        registry = json.loads((ROOT / "registry/models.json").read_text())
        entry = next(r for r in registry["entries"]
                     if r["architecture"] == manifest["architectures"][0])
        self.assertIn(manifest["manifest_id"],
                      [entry["aot_manifest_id"], *entry.get("aot_manifest_ids", [])],
                      "the V4.1 adapter cannot discover the SM103 package")
        self.assertTrue(manifest["triton_runtime_compile"])
        # The SM100 V4.1 path: FlashMLA's legacy library (V4 KV layout),
        # TRT-LLM MXFP4 experts, no Hopper Marlin or FA3 binaries.
        files = [row["file"] for row in manifest["kernels"]]
        self.assertIn("libqvac_grid_flashmla_sm103_aot.so", files)
        for name in files:
            if name != "libqvac_grid_flashmla_sm103_aot.so":
                self.assertTrue(name.endswith("_sm103a.so"), name)
            self.assertNotRegex(name, "marlin|flash_ops")
        for row in manifest["kernels"]:
            self.assertEqual(row["tensor_parallel_size"], tp, row["file"])
            self.assertEqual(row["sm_target"], "sm103", row["file"])
        recipes = {r["operation"] for r in manifest["flashinfer_modules"]}
        self.assertEqual(recipes, {"sampling", "trtllm_comm", "flashinfer_globaltimer", "trtllm_fused_moe"})
        # The custom all-reduce and the fused MoE/attention post collectives
        # serve the package's world size; FlashInfer's TRT-LLM all-reduce is
        # not used for it.
        dispatch = json.loads((package / "kernel_dispatch.json").read_text())
        self.assertEqual(dispatch["dsv41_prefer_custom_all_reduce"],
                         {"world_sizes": [tp], "hidden_size": 5120})
        modules = spec_files(f"deepseek_v41_tp{tp}", "sm103", SPECS, "tvm_ffi")
        for stem in ("moe_finalize_all_reduce_mhc_post_{}_5120_1_5_true_fp32_t_true",
                     "moe_finalize_all_reduce_mhc_post_{}_5120_6_5_true_fp32_t_true",
                     "moe_finalize_all_reduce_mhc_post_combine_norm_quant_{}_5120_6_5_true_fp32_t_true_true"):
            for world in (4, 8):
                name = "libqvac_grid_jit_" + stem.format(world) + "_sm103a.so"
                self.assertEqual(name in modules, world == tp, name)
        self.assertIn(f"libqvac_grid_jit_custom_all_reduce_bf16_t_{tp}_true_sm103a.so", modules)
        # The DSpark draft head's vocabulary gather needs the push module of its world size.
        self.assertIn(f"libqvac_grid_jit_nvlink_comm_push_fp32_t_true_world{tp}_sm103a.so", modules)
        # vocab_gather.cpp finds the push and pull modules by selector.
        kernels = json.loads((package / "manifest.json").read_text())["kernels"]
        for expected in (
            {"operation_family": "nvlink_all_gather_push", "dtype": "float32", "world_size": str(tp)},
            {"operation_family": "nvlink_all_gather_pull", "dtype": "float32", "num_unroll": "4"},
        ):
            found = [k for k in kernels if expected.items() <= k["selectors"].items()]
            self.assertEqual(len(found), 1, expected)
        # The tuning table holds the per-rank GEMM shapes of this TP size.
        table = json.loads((package / "tuning.json").read_text())["tables"][0]
        self.assertEqual(table["_metadata"]["gpu"], "NVIDIA B300 SXM6 AC")
        shapes = {(r["n"], r["k"]) for r in table["flashinfer"]}
        self.assertTrue({(5120, 8192 // tp), (5120, 2304 // tp)} <= shapes, sorted(shapes))

    def test_sm103_glm_package_contract(self):
        manifest = json.loads((TEMPLATES / "sm103/glm5_next/manifest.json").read_text())
        self.assertEqual(manifest["architectures"], ["Glm5NextForConditionalGeneration"])
        registry = json.loads((ROOT / "registry/models.json").read_text())
        entry = next(r for r in registry["entries"]
                     if r["architecture"] == manifest["architectures"][0])
        self.assertEqual(entry["native_status"], "complete")
        self.assertIn(manifest["manifest_id"],
                      [entry["aot_manifest_id"], *entry.get("aot_manifest_ids", [])],
                      "shared adapter cannot discover the SM103 package")
        self.assertTrue(manifest["triton_runtime_compile"])
        # SM10x defaults use tensor-core NVFP4 and TRT-LLM sparse MLA.
        # Hopper Marlin and FA3 binaries must never leak into this package.
        for row in manifest["kernels"]:
            self.assertTrue(row["file"].endswith("_sm103a.so"))
            self.assertNotRegex(row["file"], "marlin|flash_ops|flashmla")
            self.assertEqual(row["selectors"].get("tp_independent"), "true")
        recipes = {r["operation"]: r for r in manifest["flashinfer_modules"]}
        core = {"trtllm_fmha", "trtllm_fused_moe", "sampling"}
        if at_pin(manifest):
            # The pinned specs add recipes; equality with them is checked below.
            self.assertLessEqual(core, set(recipes))
        else:
            self.assertEqual(set(recipes), core)
        operations = {r["semantic_operation"] for r in manifest["kernels"]}
        self.assertTrue({"speculative_tree", "speculative_sampling_4_True"} <= operations)
        if at_pin(manifest):
            self.assertEqual(manifest["flashinfer_modules"],
                             flashinfer_runtime.runtime_records("glm5_next", "sm103"),
                             "manifest recipes differ from the sidecar's pinned recipes")
        self.assertIn("__tvm_ffi_trtllm_fp4_block_scale_moe",
                      recipes["trtllm_fused_moe"]["entrypoints"])
        # Preparation for the pinned commit adds the Triton call ABIs.
        self.assertEqual({d["name"] for d in manifest["data_files"]},
                         {"custom_all_reduce_v2", "tuning", "kernel_dispatch"}
                         | ({"triton_call_abis"} if at_pin(manifest) else set()))
        policy = json.loads((TEMPLATES / "sm103/glm5_next/kernel_dispatch.json").read_text())
        self.assertEqual(policy["hc_prenorm"], {
            "header": "deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh",
            "function": "sm100_tf32_hc_prenorm_gemm_impl",
            "barriers_per_stage": 4, "shared_memory": "device_capacity"})
        self.assertEqual(policy["mqa_logits"], {"abi": "umma"})
        tuning = json.loads((TEMPLATES / "sm103/glm5_next/tuning.json").read_text())
        self.assertEqual(tuning["provenance"]["target"], "sm103")
        self.assertEqual(tuning["provenance"]["upstream_sglang_commit"],
                         manifest["upstream_sglang_commit"])
        keys = [(r["kernel"], tuple(r["key"])) for r in tuning["tables"][0]["triton"]]
        self.assertTrue(keys, "default single-token KDA reroute needs recorded tuning")
        self.assertEqual(len(keys), len(set(keys)), "ambiguous Triton tuning key")
        # GLM's 64 KDA heads are 64, 32, 16 or 8 per rank (attention DP, TP2,
        # TP4, TP8). Both small fused grids and large unfused prefills need
        # the tuned choices at each; a missing row stalls the first request.
        required = {key for h in (8, 16, 32, 64) for key in (
            ("kda_gate_chunk_cumsum_vector_kernel", (h, 128, 64, 1, 1)),
            ("chunk_kda_fwd_kernel_inter_solve_fused", (h, 128, 16, 128, 1, 1)),
            ("chunk_kda_fwd_kernel_inter_solve_fused", (h, 128, 16, 0, 0, 0)),
            ("_recompute_w_u_fwd_kernel", (h, 128, 128, 64, 1)),
            ("chunk_kda_fwd_kernel_intra_token_parallel", (128, h)))}
        self.assertEqual(required - set(keys), set(), "missing rank-local KDA tuning")
        # Selection of the router GEMM's split stays device-derived.
        router = [r for r in manifest["kernels"] if r["selectors"].get("n") == "288"
                  and r["selectors"].get("k") == "4096"]
        if at_pin(manifest):
            # At the pin one tiny_gemm module holds every legal schedule and
            # the server chooses with the device's cluster occupancy.
            router, = router
            self.assertEqual(router["selectors"]["operation_family"], "tiny_gemm")
            clusters = {s[1] for s in json.loads(router["selectors"]["mma_schedules"])}
            self.assertGreaterEqual(clusters, {2, 3})
            self.assertIn("tiny_gemm_schedule_probe",
                          {r["semantic_operation"] for r in manifest["kernels"]})
        else:
            # The earlier tiny-GEMM selector fits N/split in one SM wave.
            # Devices with 144-287 SMs select split=2 here; 96-143 SMs select
            # split=3. Retain both specializations.
            router_splits = {r["selectors"].get("n_split") for r in router}
            self.assertGreaterEqual(router_splits, {"2", "3"})
        # Pooled DSA decode needs the DeepSeek V4 top-k plan/transform module.
        # Its persistent grids must match the recorded probe.
        records = {r["semantic_operation"]: r for r in manifest["kernels"]}
        topk = records["sgl_kernel_jit_dpsk_v4_topk_v2_true"]
        self.assertIn("sgl_kernel_jit_occupancy_cluster_probe", records)
        self.assertIn("__tvm_ffi_topk_plan", topk["entrypoints"])
        if at_pin(manifest):
            spec = json.loads((SPECS / "tvm_ffi_modules.json").read_text())
            module = next(m for m in spec["modules"] if m["id"] == "dpsk_v4_topk_v2_true")
            flags = module["extra_cuda_cflags"] + module["extra_cuda_cflags_by_target"]["sm103"]
            for shape, selector in (("C8_OCC2", "c8_occ2"), ("C16_OCC1", "c16_occ1")):
                value = topk["selectors"]["max_active_clusters_" + selector]
                self.assertIn("-DSGL_TOPK_V2_MAX_" + shape + "=" + value, flags)

    def test_flashinfer_tables_have_device_stamps(self):
        for template in templates():
            path = template / "tuning.json"
            if not path.exists():
                continue
            tuning = json.loads(path.read_text())
            for table in tuning.get("tables", [tuning]):
                if any(table.get(k) for k in ("flashinfer", "flashinfer_trtllm_moe",
                                              "bf16_gemm_modules")):
                    self.assertTrue(table.get("_metadata", {}).get("gpu"), str(path))

    def test_trtllm_moe_rows_record_formats_the_runtime_requests(self):
        # AutotuneTable keys a row by the runner's activation and weight
        # formats; a row with other formats is never selected.
        header = (ROOT / "include/qvac_grid/kernels/autotune_table.h").read_text()
        requested = set(re.findall(r"kTrtllm\w+MoeFormats\{(\d+), (\d+)\}", header))
        self.assertTrue(requested)
        for template in templates():
            path = template / "tuning.json"
            if not path.exists():
                continue
            tuning = json.loads(path.read_text())
            for table in tuning.get("tables", [tuning]):
                for row in table.get("flashinfer_trtllm_moe", []):
                    self.assertIn("extras", row, str(path))
                    self.assertIn(tuple(row["extras"][5:7]), requested, str(path))

    def test_templates_exist(self):
        self.assertTrue(templates(), f"no package templates in {TEMPLATES}")
        self.assertIn("libqvac_grid_flashmla_sm90_aot.so", fixed_outputs())

    def test_records_name_build_outputs(self):
        for template in templates():
            target, package = template.parent.name, template.name
            with self.subTest(package=f"{target}/{package}"):
                committed = json.loads((template / "manifest.json").read_text())
                self.assertEqual(committed["target"], target)
                manifest, specs = self.build[template]
                files = [r["file"] for r in manifest["kernels"]]
                self.assertEqual(len(files), len(set(files)), "duplicate kernel records")
                unbuildable = sorted(set(files) - buildable(target, specs))
                self.assertEqual(unbuildable, [], "records no spec or CMake project builds")
                # tvm-ffi modules belong to the package that uses them.
                spec = spec_files(package, target, specs, "tvm_ffi")
                modules = {r["file"] for r in manifest["kernels"]
                           if r.get("abi_kind") == "tvm_ffi_safe_call"}
                self.assertEqual(sorted(modules - spec), [],
                                 "tvm-ffi records whose spec entry is not of this package")

    def test_spec_entries_are_packaged(self):
        for template in templates():
            target, package = template.parent.name, template.name
            with self.subTest(package=f"{target}/{package}"):
                manifest, specs = self.build[template]
                listed = {r["file"] for r in manifest["kernels"]}
                self.assertEqual(sorted(spec_files(package, target, specs) - listed), [],
                                 "spec entries the template does not list")

    def test_tvm_records_list_their_spec_wrappers(self):
        # The runtime refuses a function its record does not list, also when
        # the built module exports it.
        checked = 0
        for template in templates():
            manifest, specs = self.build[template]
            wrappers = {e["id"]: {f"__tvm_ffi_{w[0]}" for w in e.get("wrappers", [])}
                        for e in json.loads((specs / "tvm_ffi_modules.json").read_text())["modules"]}
            for record in manifest["kernels"]:
                expected = wrappers.get(record.get("semantic_operation"))
                if record.get("abi_kind") != "tvm_ffi_safe_call" or not expected:
                    continue
                checked += 1
                with self.subTest(package=f"{template.parent.name}/{template.name}", file=record["file"]):
                    self.assertEqual(set(record["entrypoints"]), expected)
        self.assertGreater(checked, 0)

    def test_hicache_packages_list_the_c10_transfers(self):
        # HiCache attach requires the C10 direct and MLA KV transfers of the
        # package that carries its transfer modules.
        library = next(e for e in json.loads((SPECS / "c10_libraries.json").read_text())["libraries"]
                       if e["id"] == "sgl_kernel_common_ops")
        transfers = {e for e in library["entrypoints"] if e.startswith("sgl_kernel::transfer_kv_")}
        self.assertEqual(len(transfers), 7)
        for template, (manifest, _) in self.build.items():
            if not any(r["selectors"].get("hicache_transfer") for r in manifest["kernels"]):
                continue
            with self.subTest(package=f"{template.parent.name}/{template.name}"):
                listed = {e for r in manifest["kernels"] if r["abi_kind"] == "c10_dispatcher"
                          for e in r["entrypoints"]}
                self.assertEqual(sorted(transfers - listed), [])

    def test_data_files_are_recorded_or_generated(self):
        for template in templates():
            manifest = json.loads((template / "manifest.json").read_text())
            for record in manifest.get("data_files", []):
                with self.subTest(file=f"{template.parent.name}/{template.name}/{record['file']}"):
                    path = template / record["file"]
                    if record["file"] in build_package.GENERATED_DATA:
                        self.assertFalse(path.exists(), "generated data file is committed")
                        continue
                    data = path.read_bytes()
                    self.assertEqual((hashlib.sha256(data).hexdigest(), len(data)),
                                     (record["sha256"], record["bytes"]))
            extra = {p.name for p in template.iterdir()} - {"manifest.json"} - {
                d["file"] for d in manifest.get("data_files", [])}
            # Recorded startup costs are evidence, not selectable package data
            # (kernels/BUILD.md). Keep them out of the runtime manifest.
            receipt = template / "speculative_costs.recorded.json"
            if receipt.exists():
                self.assertNotIn(receipt.name, {
                    d["file"] for d in manifest.get("data_files", [])})
                record = json.loads(receipt.read_text())
                self.assertEqual(record["status"],
                                 "measurement record; not registered as package data")
                extra.discard(receipt.name)
            self.assertEqual(extra, set(), f"{template}: files the manifest does not list")

    def test_records_use_the_build_provenance_schema(self):
        # build_package.py writes records with refresh_package.update_record;
        # a template in another schema never matches a package built from it.
        keys = {"producer", "component", "cuda_compiler", "cxx_compiler",
                "dependencies", "kernel_sources_sha256"}
        for template in templates():
            manifest = json.loads((template / "manifest.json").read_text())
            for record in manifest["kernels"]:
                with self.subTest(file=f"{template.parent.name}/{template.name}/{record['file']}"):
                    self.assertEqual(set(record["provenance"]), keys)
                    self.assertEqual(record["source_sha256"],
                                     record["provenance"]["kernel_sources_sha256"])

    def test_record_selection_metadata_matches_manifest(self):
        # KernelManifest validates these before resolving TP-independent
        # capabilities too; zero is not a wildcard rank count.
        for template in templates():
            manifest = json.loads((template / "manifest.json").read_text())
            for record in manifest["kernels"]:
                with self.subTest(file=f"{template.parent.name}/{template.name}/{record['file']}"):
                    self.assertGreater(record["tensor_parallel_size"], 0)
                    self.assertEqual(record["sm_target"], manifest["target"])
                    self.assertIn(record["architecture"], manifest["architectures"])


if __name__ == "__main__":
    unittest.main()
