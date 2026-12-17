#!/usr/bin/env python3
"""Write kernels/LICENSE_INVENTORY.md: the licenses of every packaged binary.

Every kernel file the package templates list (kernels[] of
kernels/packages/<target>/<package>/manifest.json, the files every build of
the package contains) is traced to the projects it is built from and listed
with the licenses that apply, their texts in kernels/licenses/, and the
SHA-256 of the validated build. Re-run after the templates change
(qvac_grid_refresh_packages does); an unclassified file, or a record without
its build provenance, fails the run. With --check it writes nothing and fails
when the committed file is out of date (registered as the CTest test
qvac_grid_license_inventory).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUTPUT = REPO / "kernels" / "LICENSE_INVENTORY.md"
TEMPLATES = REPO / "kernels" / "packages"

# license key -> (label, license texts in kernels/licenses)
LICENSES = {
    "sglang": ("SGLang, Apache-2.0", "sglang.txt"),
    "sglang-moe-finalize": ("SGLang grouped MoE finalize source notice", "sglang-moe-finalize-NOTICE.txt"),
    "sglang-indexer": ("SGLang fused prefill scorer source notice", "sglang-indexer-NOTICE.txt"),
    "sglang-qsa-sparse-decode": ("SGLang QSA sparse decode source notice", "sglang-qsa-sparse-decode-NOTICE.txt"),
    "sglang-3p": ("SGLang third-party notices", "sglang-kernel-THIRDPARTYNOTICES.txt"),
    "flashinfer": ("FlashInfer, Apache-2.0", "flashinfer.txt, flashinfer-NOTICE.txt"),
    "cutlass": ("CUTLASS, BSD-3-Clause", "cutlass.txt"),
    "flashmla": ("FlashMLA, MIT", "flashmla.txt"),
    "flash-attention": ("flash-attention / FA4, BSD-3-Clause", "flash-attention.txt"),
    "marlin": ("IST-DASLab Marlin, Apache-2.0", "marlin.txt"),
    "vllm": ("vLLM, Apache-2.0", "vllm.txt"),
    "causal-conv1d": ("causal-conv1d, BSD-3-Clause", "causal-conv1d.txt"),
    "deepep": ("DeepEP, MIT", "DeepEP.txt"),
    "deepselect": ("DeepSelect, MIT", "deepselect.txt"),
    "tvm-ffi": ("Apache TVM FFI headers, Apache-2.0", "apache-tvm-ffi.txt, apache-tvm-ffi-NOTICE.txt"),
    "pytorch": ("LibTorch (PyTorch) headers, BSD-3-Clause", "pytorch.txt"),
}

# Conservative source-license closure for each exported family, including compiler
# runtime dependencies. CuTe DSL outputs and NVIDIA DSL runtime are excluded.
BUNDLE_LICENSES = {
    "flashinfer": ["flashinfer.txt", "flashinfer-NOTICE.txt", "cutlass.txt",
                  "apache-tvm-ffi.txt", "apache-tvm-ffi-NOTICE.txt", "pytorch.txt",
                  "sglang-kernel-THIRDPARTYNOTICES.txt"],
    "flashinfer_cubin": ["flashinfer.txt", "flashinfer-NOTICE.txt", "cutlass.txt",
                        "sglang-kernel-THIRDPARTYNOTICES.txt"],
    "deep_gemm": ["sgl-deep-gemm.txt", "deepgemm.txt", "cutlass.txt"],
    "triton": ["sglang.txt", "sglang-kernel-THIRDPARTYNOTICES.txt", "triton.txt",
               "flash-linear-attention.txt", "causal-conv1d.txt", "vllm.txt",
               "xgrammar.txt", "xgrammar-NOTICE.txt"],
    "tilelang": ["sglang.txt", "sglang-kernel-THIRDPARTYNOTICES.txt", "tilelang.txt",
                 "apache-tvm.txt", "apache-tvm-NOTICE.txt", "apache-tvm-ffi.txt",
                 "apache-tvm-ffi-NOTICE.txt", "cutlass.txt"],
}


def bundle_license_names(entry: dict) -> list[str]:
    names = BUNDLE_LICENSES[entry["family"]]
    request = json.loads(entry["identity"])
    if request.get("kernel") == "qvac_grid_triton_kernels.qvac_grid.fused_indexer_prefill._score_32_heads":
        return [*names, "sglang-indexer-NOTICE.txt"]
    if request.get("kernel") == "qvac_grid_triton_kernels.qvac_grid.grouped_moe_finalize._finalize_shared":
        return [*names, "sglang-moe-finalize-NOTICE.txt"]
    if request.get("kernel", "").startswith("qvac_grid_triton_kernels.qvac_grid.qsa_sparse_decode."):
        return [*names, "sglang-qsa-sparse-decode-NOTICE.txt"]
    return names


def bundle_inventory(root: Path) -> str:
    from kernel_bundle import validate_bundle
    manifest = validate_bundle(root)
    lines = ["# Prebuilt kernel bundle license inventory", "",
             f"Package SHA-256: `{manifest['package_sha256']}`; SM: {manifest['arch']}; format: {manifest['format']}.", "",
             "| Request key | Family | File | SHA-256 | Source licenses/notices |",
             "|---|---|---|---|---|"]
    package = json.loads((Path(root) / "package-manifest.json").read_text())
    for name, file in package.get("installed_files", {}).items():
        _, keys = classify(name)
        texts = "; ".join(LICENSES[key][0] for key in keys)
        lines.append(f"| package | {file['distribution']}=={file['version']} | "
                     f"`{name}` -> user install `{file['path']}` | `{file['sha256']}` | {texts} |")
    for entry in manifest["entries"]:
        required = {"licenses/" + name for name in bundle_license_names(entry)}
        if not required <= {file["path"] for file in entry["licenses"]}:
            raise ValueError("bundle source license closure is incomplete: " + entry["key"])
        for file in entry["files"].values():
            location = file['path']
            if 'distribution' in file:
                location = f"user install: {file['distribution']}=={file['version']}: {location}"
            lines.append(f"| `{entry['key']}` | {entry['family']} | `{location}` | `{file['sha256']}` | "
                         + ", ".join(sorted(required)) + " |")
    return "\n".join(lines) + "\n"


COMMON_OPS = ["sglang", "sglang-3p", "flashinfer", "cutlass", "pytorch"]


def classify(name: str) -> tuple[str, list[str]]:
    if name.startswith("common_ops") or name.startswith("libsgl_kernel_common_ops"):
        return "sgl-kernel common_ops", COMMON_OPS
    if name.startswith("libsgl_fa3"):
        return "sgl-fa3", ["sglang", "flash-attention", "cutlass", "pytorch"]
    if name.startswith("libsgl_kernel_flash_ops"):
        return "sgl-kernel FA3", ["sglang", "flash-attention", "cutlass", "pytorch"]
    if name.startswith("deep_gemm_"):
        raise SystemExit("DeepGEMM kernels compile at run time and must not be packaged: " + name)
    if name.startswith("libqvac_grid_flashmla"):
        return "FlashMLA", ["flashmla", "sglang", "cutlass", "flash-attention", "pytorch"]
    if "flashinfer" in name:
        raise SystemExit("FlashInfer executables must not be packaged: " + name)
    # Triton, TileLang and CuTe DSL kernels compile at run time and are never
    # packaged; anything else unclassified fails below.
    if name == "libcute_dsl_runtime.so":
        raise SystemExit("license_inventory: libcute_dsl_runtime.so must not be packaged "
                         "(NVIDIA's license does not allow redistribution)")
    jit = name.startswith(("sgl_kernel_jit__", "libqvac_grid_jit_", "libqvac_grid_qsa_indexer",
                           "libqvac_grid_hyperconnection", "libqvac_grid_store_kvcache"))
    if jit:
        keys = ["sglang"]
        if "marlin" in name:
            keys.append("marlin")
        if "topk_v2" in name:
            keys += ["vllm", "flashinfer"]
        if "per_token_group_quant_8bit_v2" in name:  # GroupReduceMax "Copied from DeepEP"
            keys.append("deepep")
        if "_kda_" in name:  # Kernel Design Agents CUTLASS kernels (BSD-3-Clause header)
            keys.append("cutlass")
        # deep_select/vendor is deepseek-ai/DeepSelect with its Kerutils subset
        # (vendor/LICENSE), built against CUTLASS headers (include_dependencies);
        # topk_bf16_small.cuh is "Adapted from" DeepSelect.
        if "_deep_select_" in name:
            keys += ["deepselect", "cutlass"]
        if "topk_bf16_small" in name:
            keys.append("deepselect")
        return "SGLang JIT (tvm-ffi) module", keys + ["tvm-ffi"]
    # First-party kernels (kernels/csrc/qvac_grid) compile against SGLang's
    # JIT headers and re-derive the arithmetic of its kernels.
    if name.startswith(("libqvac_grid_hc_combine_norm", "libqvac_grid_dp_reduce_scatter",
                        "libqvac_grid_bf16_sequential_k_gemm", "libqvac_grid_route_permute_prepare",
                        "libqvac_grid_dp_ring_reduce_scatter", "libqvac_grid_dp_sparse_reduce_scatter",
                        "libqvac_grid_dp_column_gather")):
        return "qvac-grid kernel on SGLang JIT headers (tvm-ffi) module", ["sglang", "tvm-ffi"]
    if name.startswith("libqvac_grid_planar_causal_conv"):
        # A CUDA port of _causal_conv1d_fwd_kernel (vLLM, after causal-conv1d).
        return ("qvac-grid kernel on SGLang JIT headers (tvm-ffi) module",
                ["sglang", "vllm", "causal-conv1d", "tvm-ffi"])
    if name.startswith("libqvac_grid_per_token_group_quant_ue8m0_mn_major"):
        # Includes per_token_group_quant_8bit_v2.cuh (GroupReduceMax "Copied from DeepEP").
        return ("qvac-grid kernel on SGLang JIT headers (tvm-ffi) module",
                ["sglang", "deepep", "tvm-ffi"])
    raise SystemExit(f"license_inventory: cannot classify {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="fail if kernels/LICENSE_INVENTORY.md is out of date")
    parser.add_argument("--bundle", type=Path, help="exported bundle directory containing bundle.json")
    args = parser.parse_args()
    if args.bundle:
        output = args.bundle / "LICENSE_INVENTORY.md"
        text = bundle_inventory(args.bundle)
        if args.check:
            return 0 if output.is_file() and output.read_text() == text else 1
        output.write_text(text)
        return 0
    lines = ["# License inventory of the packaged kernels", "",
             "Generated by `tools/aot/license_inventory.py` from the package templates in",
             "`packages/`: every kernel binary a build of each package contains, with the",
             "SHA-256 of the validated build. License texts are in `licenses/`;",
             "`THIRD_PARTY_NOTICES.md` explains the origins.",
             "Optional prebuilt cache bundles carry a separate inventory generated with",
             "`tools/aot/license_inventory.py --bundle DIR`; CuTe DSL outputs are excluded.",
             ""]
    summary: dict[tuple[str, str, tuple], int] = {}
    per_file: list[str] = []
    for manifest_path in sorted(TEMPLATES.glob("*/*/manifest.json")):
        package = f"{manifest_path.parent.parent.name}/{manifest_path.parent.name}"
        for record in sorted(json.loads(manifest_path.read_text())["kernels"],
                             key=lambda r: r["file"]):
            if not record.get("provenance", {}).get("producer"):
                raise SystemExit(f"license_inventory: {package}/{record['file']} records "
                                 "no build provenance")
            family, keys = classify(record["file"])
            summary[(package, family, tuple(keys))] = summary.get(
                (package, family, tuple(keys)), 0) + 1
            per_file.append(f"| {package} | `{record['file']}` | {family} | "
                            + "; ".join(LICENSES[k][0] for k in keys)
                            + f" | `{record['sha256'][:16]}` |")
    lines += ["## Summary", "", "| Package | Binaries | Count | Licenses |", "|---|---|---|---|"]
    for (package, family, keys), count in sorted(summary.items()):
        lines.append(f"| {package} | {family} | {count} | "
                     + "; ".join(LICENSES[k][0] for k in keys) + " |")
    lines += ["", "## License texts", "", "| License | Text |", "|---|---|"]
    for key, (label, text) in LICENSES.items():
        lines.append(f"| {label} | {text} |")
    lines += ["", f"## Every binary ({len(per_file)})", "",
              "| Package | File | Built from | Licenses | Validated SHA-256 (prefix) |",
              "|---|---|---|---|---|"] + per_file
    text = "\n".join(lines) + "\n"
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != text:
            print(f"license_inventory: {OUTPUT.relative_to(REPO)} is out of date; "
                  "run tools/aot/license_inventory.py and commit the result")
            return 1
        print(f"license_inventory: {len(per_file)} binaries, {OUTPUT.relative_to(REPO)} is up to date")
        return 0
    OUTPUT.write_text(text)
    print(f"license_inventory: {len(per_file)} binaries -> {OUTPUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
