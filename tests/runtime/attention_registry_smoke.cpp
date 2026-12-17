#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/radix_attention.h"

#include <iostream>
#include <thread>

using namespace qvac_grid;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
class Leaf final : public MambaAttnBackendBase {
 public:
  explicit Leaf(std::string name) : name(std::move(name)) {}
  std::string name;
};
struct Parameters { std::string name; };
}
int main(int argc, char** argv) {
  try {
    const auto& catalog = attention_backend_registry();
    const std::vector<std::string> names = {"dsa", "dsv4", "fa3", "flashinfer", "gdn", "kda", "qsa", "triton"};
    require(catalog.names() == names, "one complete attention catalog");
    if (argc == 2 && std::string(argv[1]) == "--names") {
      for (const auto& name : names) std::cout << name << '\n';
      return 0;
    }
    AttentionBackendRegistry registry;
    for (const auto* name : {"flashinfer", "triton", "gdn", "kda", "qsa"})
      registry.register_backend(name, [name](const AttentionBackendContext&) {
        return std::make_unique<Leaf>(name);
      });
    if (argc == 5 && std::string(argv[1]) == "--wrapper") {
      const std::string kind = argv[2];
      AttentionBackendConfig config;
      config.hybrid_gdn = kind == "gdn" || kind == "qsa";
      config.hybrid_kda = kind == "kda";
      config.qsa = kind == "qsa";
      config.use_mla_backend = config.hybrid_kda;
      config.is_draft_worker = std::string(argv[3]) == "1";
      config.full_attention_layer_ids = {1, 3};
      const bool split = std::string(argv[4]) == "1";
      auto backend = registry.build({"flashinfer", split ? "triton" : "flashinfer", false}, config);
      auto& hybrid = dynamic_cast<HybridLinearAttnBackend&>(*backend);
      for (std::int64_t layer = 0; layer < 5; ++layer) {
        auto& selected = hybrid.backend_for_layer(layer);
        if (auto* full = dynamic_cast<HybridAttnBackend*>(&selected))
          std::cout << dynamic_cast<Leaf&>(full->select_backend(ForwardMode::EXTEND)).name << '/'
                    << dynamic_cast<Leaf&>(full->select_backend(ForwardMode::DECODE)).name << '\n';
        else std::cout << dynamic_cast<Leaf&>(selected).name << '\n';
      }
      return 0;
    }
    std::thread check([&] { require(&catalog == &attention_backend_registry(), "catalog is process-wide"); });
    check.join();
    for (const auto* name : {"dsa", "dsv4", "fa3", "flashinfer", "gdn", "kda", "triton"}) {
      bool rejected = false;
      try { (void)catalog.create(name); }
      catch (const std::invalid_argument& e) {
        rejected = std::string(e.what()).find(name) != std::string::npos;
      }
      require(rejected, "missing pools/kernels must reject by backend name");
    }
    auto qsa = catalog.create("qsa");
    require(qsa != nullptr, "QSA construction needs no model factory");
    registry.register_backend("resource", [](const AttentionBackendContext& context) {
      return std::make_unique<Leaf>(context.get<Parameters>("resource").name);
    });
    AttentionBackendContext first, second;
    first.bind(Parameters{"first"}); second.bind(Parameters{"second"});
    auto a = registry.create("resource", first), b = registry.create("resource", second);
    require(dynamic_cast<Leaf&>(*a).name == "first" && dynamic_cast<Leaf&>(*b).name == "second",
            "target/draft resources must stay independent");
    require(a.get() != registry.create("resource", first).get(), "factories create independent state");
    AttentionBackendConfig invalid;
    invalid.hybrid_gdn = invalid.hybrid_kda = true;
    bool rejected = false;
    try { (void)registry.build({"flashinfer", "flashinfer", false}, invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "ambiguous linear backend must reject");
    invalid.hybrid_kda = false; invalid.qsa = true;
    rejected = false;
    try { (void)registry.build({"missing", "missing", false}, invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "QSA wrapper must not hide an invalid selection");
    std::cout << "attention registry smoke passed\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
