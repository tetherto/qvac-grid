#include "qvac_grid/model_loader/kernel_manifest.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() {
  const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto directory = std::filesystem::temp_directory_path() /
                         ("sgl-aot-integrity-" + std::to_string(nonce));
  try {
    require(qvac_grid::sha256_hex("") ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "empty SHA-256 changed");
    require(qvac_grid::sha256_hex("abc") ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "short SHA-256 changed");
    const std::string long_input(1000000, 'a');
    require(qvac_grid::sha256_hex(long_input) ==
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        "multiblock SHA-256 changed");
    std::filesystem::create_directory(directory);
    const auto hash_input = directory / "hash-input";
    std::ofstream(hash_input, std::ios::binary) << long_input;
    require(qvac_grid::sha256_file(hash_input) == qvac_grid::sha256_hex(long_input),
        "streaming SHA-256 differs from feature SHA-256");
    const auto artifact = directory / "test.so";
    std::ofstream(artifact, std::ios::binary) << 'x';
    const std::string manifest_text = R"json({
      "format_version": 3,
      "manifest_id": "integrity-test-v3",
      "target": "sm90",
      "architectures": ["DeepseekV4ForCausalLM"],
      "upstream_sglang_commit": ")json" + std::string(qvac_grid::KernelManifest::runtime_sglang_commit()) + R"json(",
      "kernels": [{
        "file": "test.so",
        "sha256": "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881",
        "bytes": 1,
        "symbol": "__tvm_ffi_test",
        "abi_kind": "tvm_ffi_safe_call",
        "entrypoints": ["__tvm_ffi_test"],
        "argument_layout": ["TVMFFIAny* args"],
        "grid_rule": "module_managed",
        "block_rule": "module_managed",
        "workspace_rule": "module_managed",
        "source_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "instantiation_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "semantic_operation": "test",
        "architecture": "DeepseekV4ForCausalLM",
        "sm_target": "sm90",
        "dtype": "mixed",
        "tensor_parallel_size": 4,
        "forward_mode": "all",
        "selectors": {"cache_family": "test", "cache_key": "test"}
      }]
    })json";
    const auto manifest = qvac_grid::KernelManifest::from_json(manifest_text);
    manifest.validate_production_abi();
    manifest.verify_all(directory);

    auto wrong_revision = manifest_text;
    const auto selected = qvac_grid::KernelManifest::runtime_sglang_commit();
    wrong_revision.replace(wrong_revision.find(selected), selected.size(), std::string(40, '0'));
    bool revision_rejected = false;
    try { (void)qvac_grid::KernelManifest::from_json(wrong_revision); }
    catch (const std::runtime_error&) { revision_rejected = true; }
    require(revision_rejected, "package from another upstream revision was accepted");

    std::ofstream(artifact, std::ios::binary | std::ios::trunc) << 'y';
    bool checksum_rejected = false;
    try {
      manifest.verify_all(directory);
    } catch (const std::runtime_error& error) {
      checksum_rejected =
          std::string(error.what()).find("SHA-256 mismatch") !=
          std::string::npos;
    }
    require(checksum_rejected, "corrupt AOT artifact was not rejected");

    std::string bad_abi = manifest_text;
    bad_abi.replace(bad_abi.find("tvm_ffi_safe_call"),
                    std::string("tvm_ffi_safe_call").size(), "python_module");
    bool abi_rejected = false;
    try {
      qvac_grid::KernelManifest::from_json(bad_abi).validate_production_abi();
    } catch (const std::runtime_error& error) {
      abi_rejected =
          std::string(error.what()).find("production AOT ABI") !=
          std::string::npos;
    }
    require(abi_rejected, "unsupported AOT ABI was not rejected");

    // A shared record is found in the target's store, <target>/_shared/<sha256>/<file>,
    // and verified there; nothing needs to be in the package directory.
    const std::string sha_x =
        "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881";
    std::string shared_text = manifest_text;
    shared_text.replace(shared_text.find("\"bytes\": 1,"), std::string("\"bytes\": 1,").size(),
                        "\"bytes\": 1, \"shared\": true,");
    const auto shared = qvac_grid::KernelManifest::from_json(shared_text);
    require(shared.artifacts().front().shared, "shared flag was not read");
    const auto package_directory = directory / "sm90" / "pkg";
    std::filesystem::create_directories(package_directory);
    const auto expected = package_directory / ".." / "_shared" / sha_x / "test.so";
    require(qvac_grid::KernelManifest::kernel_path(package_directory, shared.artifacts().front()) ==
                expected, "shared kernel path changed");
    require(qvac_grid::KernelManifest::kernel_path(package_directory, manifest.artifacts().front()) ==
                package_directory / "test.so", "package kernel path changed");
    bool missing_rejected = false;
    try { shared.verify_all(package_directory); }
    catch (const std::runtime_error&) { missing_rejected = true; }
    require(missing_rejected, "missing shared kernel was not rejected");
    std::filesystem::create_directories(expected.parent_path());
    std::ofstream(expected, std::ios::binary) << 'x';
    shared.verify_all(package_directory);
    std::ofstream(expected, std::ios::binary | std::ios::trunc) << 'y';
    bool shared_corrupt_rejected = false;
    try { shared.verify_all(package_directory); }
    catch (const std::runtime_error& error) {
      shared_corrupt_rejected =
          std::string(error.what()).find("SHA-256 mismatch") != std::string::npos;
    }
    require(shared_corrupt_rejected, "corrupt shared kernel was not rejected");
    // The hash names a directory: anything but lowercase hex is refused.
    std::string traversal = shared_text;
    traversal.replace(traversal.find(sha_x), sha_x.size(), "../" + sha_x.substr(3));
    bool traversal_rejected = false;
    try { (void)qvac_grid::KernelManifest::from_json(traversal); }
    catch (const std::runtime_error&) { traversal_rejected = true; }
    require(traversal_rejected, "shared record with a path in its hash was accepted");

    std::filesystem::remove_all(directory);
    std::cout << "kernel_manifest_integrity_smoke: PASS\n";
    return 0;
  } catch (const std::exception& error) {
    std::filesystem::remove_all(directory);
    std::cerr << "kernel_manifest_integrity_smoke: FAIL: " << error.what()
              << '\n';
    return 1;
  }
}
