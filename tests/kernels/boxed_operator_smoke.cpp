#include "qvac_grid/kernels/boxed_operator.h"
#include "qvac_grid/kernels/flash_attention_ops.h"
#include <torch/library.h>
#include <iostream>

// Only the sgl_fa3 namespace is registered: construction must not require
// common_ops' removed sgl_kernel:: FA3 operators, and a package recording them
// is rejected. The GPU numerical test exercises the real wheel.
TORCH_LIBRARY(sgl_fa3, m) {
  m.def("fwd(Tensor q) -> Tensor");
  m.def("get_scheduler_metadata(Tensor q) -> Tensor");
}
TORCH_LIBRARY(qvac_grid_abi_test, m) {
  m.def("old(int value) -> int");
  m.def("extended(int value, int heads_per_group=0) -> int");
  m.def("required(int value, int missing) -> int");
}

int main() {
  try {
    qvac_grid::FlashAttentionOps fa3(std::unique_ptr<qvac_grid::AotLibrary>{});
    for (const std::string name : {"sgl_kernel", "sgl_fa3"}) {
      const std::string record = R"({"format_version":3,"manifest_id":"abi-test","target":"sm90",
        "architectures":["Test"],"upstream_sglang_commit":")" +
        std::string(qvac_grid::KernelManifest::runtime_sglang_commit()) + R"(","kernels":[{
        "file":"test.so","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "bytes":1,"semantic_operation":")" + name + R"(_fwd","architecture":"Test","sm_target":"sm90",
        "dtype":"any","tensor_parallel_size":1,"forward_mode":"any","abi_kind":"c10_dispatcher",
        "argument_layout":["c10_schema"],"grid_rule":"module_managed","block_rule":"module_managed",
        "workspace_rule":"caller","source_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "instantiation_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "symbol":")" + name + R"(::fwd","selectors":{"library":")" + name + R"(","abi_family":"c10_dispatcher"},"entrypoints":[")" +
        name + "::fwd\",\"" + name + "::get_scheduler_metadata\"]}]}";
      const auto manifest = qvac_grid::KernelManifest::from_json(record);
      manifest.validate_production_abi();
      auto invalid = record;
      const auto qualified = name + "::fwd";
      for (auto position = invalid.find(qualified); position != std::string::npos;
           position = invalid.find(qualified))
        invalid.replace(position, qualified.size(), "unqualified_fwd");
      bool invalid_abi = false;
      try { qvac_grid::KernelManifest::from_json(invalid).validate_production_abi(); }
      catch (const std::runtime_error&) { invalid_abi = true; }
      if (!invalid_abi) throw std::runtime_error("unqualified dispatcher ABI accepted");
      qvac_grid::KernelSelection selection;
      selection.architecture = "Test"; selection.sm_target = "sm90"; selection.tensor_parallel_size = 1;
      if (name == "sgl_kernel") {
        bool rejected = false;
        try { (void)qvac_grid::resolve_fa3_artifact(manifest, selection); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("sgl_kernel:: FA3 exports accepted");
        continue;
      }
      if (qvac_grid::resolve_fa3_artifact(manifest, selection).operation != name + "_fwd")
        throw std::runtime_error("FA3 package exports were not selected");
      selection.tensor_parallel_size = 2;
      bool wrong_tp = false;
      try { (void)qvac_grid::resolve_fa3_artifact(manifest, selection); }
      catch (const std::invalid_argument&) { wrong_tp = true; }
      if (!wrong_tp) throw std::runtime_error("FA3 selection ignored tensor parallel layout");
    }
    const auto lookup = [](const char* name) {
      return c10::Dispatcher::singleton().findSchemaOrThrow(name, "");
    };
    std::vector<c10::IValue> args{std::int64_t{7}};
    qvac_grid::append_boxed_defaults(lookup("qvac_grid_abi_test::old"), args);
    if (args.size() != 1) throw std::runtime_error("old ABI changed");
    qvac_grid::append_boxed_defaults(lookup("qvac_grid_abi_test::extended"), args);
    if (args.size() != 2 || args[1].toInt() != 0)
      throw std::runtime_error("appended schema default missing");
    bool rejected = false;
    args.resize(1);
    try { qvac_grid::append_boxed_defaults(lookup("qvac_grid_abi_test::required"), args); }
    catch (const std::runtime_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("required ABI extension accepted");
    std::cout << "sgl_fa3 namespace and boxed ABI defaults pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
