#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/speculative/ngram_info.h"
#include <limits>

#include <iostream>
#include <thread>

using namespace qvac_grid;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
class Plan final : public PagedAttentionPlan {
 public:
  using PagedAttentionPlan::PagedAttentionPlan;
  void plan(const at::Tensor&, const at::Tensor&, const at::Tensor&,
            std::int64_t, ForwardMode, std::optional<std::int64_t>) override {}
 protected:
  void bind_wrapper(FullAttentionBatch&) const override {}
};
class Leaf final : public MambaAttnBackendBase {
 public:
  explicit Leaf(std::string name) : name(std::move(name)) {}
  std::string name;
  mutable std::string trace;
  std::unique_ptr<PagedAttentionPlan> create_plan(bool graph) override {
    trace += graph ? "graph_plan," : "eager_plan,";
    return std::make_unique<Plan>(*this);
  }
  bool capture_extend = true;
  bool supports_prefill_graph_extend() const override { return capture_extend; }
  bool prefill_graph_extend_active() const override { return true; }
  std::shared_ptr<AttentionMetadata> init_prefill_graph_metadata(ForwardBatch&) override {
    trace += "capture_meta,";
    return std::make_shared<AttentionMetadata>();
  }
  void refresh_prefill_graph_metadata(const std::shared_ptr<AttentionMetadata>& metadata,
                                     ForwardBatch&) override {
    require(metadata != nullptr, "refresh requires captured metadata");
    trace += "refresh_meta,";
  }
  void validate_elastic_cuda_graph_recapture() const override { trace += "recapture,"; }
  void init_forward_metadata_out_graph(ForwardBatch&, bool capture) override {
    trace += capture ? "capture," : "out,";
  }
  void init_forward_metadata_in_graph(ForwardBatch&) override { trace += "in,"; }
  void init_cuda_graph_state(std::int64_t, std::int64_t) override { trace += "state,"; }
  std::int64_t get_cuda_graph_seq_len_fill_value() const override { return 1; }
  at::Tensor forward_decode(const at::Tensor& q, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override {
    trace += "decode,"; return q;
  }
  at::Tensor forward_extend(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override {
    require(k.sizes() == at::IntArrayRef({2, 1, 3}), "K reshape");
    require(v.sizes() == at::IntArrayRef({2, 1, 4}), "V reshape");
    trace += "extend,"; return q;
  }
};
}
int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::string(argv[1]) == "--logical-dispatch") {
      auto full = std::make_unique<Leaf>("full"), linear = std::make_unique<Leaf>("linear");
      auto* f = full.get(); auto* l = linear.get();
      HybridLinearAttnBackend backend(std::move(full), std::move(linear), {0});
      ForwardBatch batch;
      batch.forward_mode = static_cast<ForwardMode>(std::stoi(argv[2]));
      if (std::stoi(argv[3])) batch.original_forward_mode = static_cast<ForwardMode>(std::stoi(argv[3]));
      const auto physical = batch.forward_mode;
      const auto original = batch.original_forward_mode;
      for (int id : {0, 1}) {
        RadixAttention layer(2, 3, .5, 1, id, 4);
        backend.forward(at::zeros({2, 6}), at::zeros({2, 1, 3}), at::zeros({2, 1, 4}),
            layer, batch, false, nullptr);
      }
      require(batch.forward_mode == physical && batch.original_forward_mode == original,
          "logical dispatch mutated the forward mode");
      std::cout << static_cast<int>(batch.logical_forward_mode()) << '|' << f->trace << '|' << l->trace << '\n';
      return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "--verify-q-len") {
      std::vector<std::int64_t> qo;
      for (int i = 3; i < argc; ++i) qo.push_back(std::stoll(argv[i]));
      try {
        const auto width = paged_attention_verify_q_len(
            at::tensor(qo, at::kLong), static_cast<ForwardMode>(std::stoi(argv[2])));
        std::cout << width << '\n';
      } catch (const std::invalid_argument&) { std::cout << "rejected\n"; }
      return 0;
    }
    if (argc == 7 && std::string(argv[1]) == "--resolve-selection") {
      const auto result = resolve_attention_backend_strs(
          {argv[2], argv[3], argv[4], std::string(argv[5]) == "1", argv[6]});
      std::cout << result.prefill << ' ' << result.decode << ' '
                << result.is_draft_override << '\n';
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--default-spec-mode") {
      std::cout << AttentionBackendConfig{}.speculative_attention_mode << '\n';
      return 0;
    }
    AttentionBackendRegistry registry;
    for (const auto* name : {"flashinfer", "triton"})
      registry.register_backend(name, [name](const AttentionBackendContext&) { return std::make_unique<Leaf>(name); });
    if (argc == 8 && std::string(argv[1]) == "--draft-selection") {
      DraftBackendFactory factory(registry, {argv[2], argv[3], argv[4], true, argv[5]},
                                  std::stoll(argv[6]), argv[7]);
      auto decode = factory.create_decode_backends();
      auto extend = factory.create_draft_extend_backend();
      std::cout << extend->prefill_attention_backend_str << ' ' << decode.size();
      for (auto& child : decode) std::cout << ' ' << child->decode_attention_backend_str;
      std::cout << '\n';
      return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--resolve-name") {
      try { std::cout << dynamic_cast<Leaf&>(*registry.create(argv[2])).name << '\n'; }
      catch (const std::invalid_argument& e) { std::cout << e.what() << '\n'; }
      return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--lifecycle") {
      auto full = std::make_unique<Leaf>("full");
      auto linear_child = std::make_unique<Leaf>("linear");
      auto* f = full.get(); auto* l = linear_child.get();
      ForwardBatch b;
      b.forward_mode = static_cast<ForwardMode>(std::stoi(argv[2]));
      const std::string action = argv[3];
      if (action == "recapture") {
        AttentionBackendConfig cfg;
        cfg.dllm = std::string(argv[4]) == "1";
        HybridAttnBackend wrapper(std::move(full), std::move(linear_child), cfg);
        wrapper.validate_elastic_cuda_graph_recapture();
        std::cout << f->trace << '|' << l->trace << '\n';
      } else {
        HybridLinearAttnBackend wrapper(std::move(full), std::move(linear_child), {0}, true);
        require(wrapper.use_captured_forward_metadata_for_breakable_cuda_graph,
                "breakable linear metadata must opt in");
        require(wrapper.linear_extend_in_graph(), "linear extend capability");
        if (action == "capture")
          (void)wrapper.init_forward_metadata_for_breakable_cuda_graph_capture(b);
        else
          wrapper.prepare_forward_metadata_for_breakable_cuda_graph_replay(
              std::string(argv[4]) == "1" ? std::make_shared<AttentionMetadata>() : nullptr, b);
        std::cout << f->trace << '|' << l->trace << '\n';
      }
      return 0;
    }
    {
      auto child = registry.create("flashinfer");
      Plan plan(*child);
      FullAttentionBatch batch;
      plan.bind(batch);
      require(batch.backend == child.get(), "draft plan binds its owning backend");
      auto hybrid = registry.build({"flashinfer", "triton", false}, {});
      batch.backend = hybrid.get();
      plan.bind(batch);
      require(batch.backend == hybrid.get(), "target plan preserves hybrid dispatch");
    }
    for (const auto* spec : {"decode", "prefill"}) {
      AttentionBackendConfig config;
      config.speculative_attention_mode = spec;
      auto backend = registry.build({"flashinfer", "triton", false}, config);
      auto& hybrid = dynamic_cast<HybridAttnBackend&>(*backend);
      for (const bool graph : {false, true}) {
        auto plan = hybrid.create_plan(graph);
        auto& selected = dynamic_cast<Leaf&>(hybrid.target_verify_backend());
        require(&plan->backend() == &selected, "verify plan belongs to selected full backend");
        require(selected.trace == (graph ? "graph_plan," : "eager_plan,"),
                "verify plan forwards graph mode");
        selected.trace.clear();
      }
      for (int mode = 1; mode <= 9; ++mode) {
        auto& leaf = dynamic_cast<Leaf&>(hybrid.select_backend(static_cast<ForwardMode>(mode)));
        std::cout << spec << ' ' << mode << ' ' << leaf.name << '\n';
      }
    }
    for (bool enabled : {false, true}) {
      for (bool linear_capture : {false, true}) {
        for (bool full_capture : {false, true}) {
          auto full = std::make_unique<Leaf>("full");
          auto linear_child = std::make_unique<Leaf>("linear");
          full->use_captured_forward_metadata_for_breakable_cuda_graph = full_capture;
          linear_child->capture_extend = linear_capture;
          HybridLinearAttnBackend wrapper(std::move(full), std::move(linear_child), {0}, enabled);
          require(wrapper.use_captured_forward_metadata_for_breakable_cuda_graph ==
                      (enabled && linear_capture && !full_capture),
                  "captured metadata requires breakable prefill and exclusive linear support");
        }
      }
    }
    int gdn_count = 0, qsa_count = 0;
    AttentionBackendConfig config;
    config.hybrid_gdn = true;
    config.full_attention_layer_ids = {1, 3};
    auto make_gdn = [&](const AttentionBackendContext&) { ++gdn_count; return std::make_unique<Leaf>("gdn"); };
    auto make_qsa = [&](const AttentionBackendContext&) { ++qsa_count; return std::make_unique<Leaf>("qsa"); };
    registry.register_backend("gdn", make_gdn);
    registry.register_backend("qsa", make_qsa);
    auto backend = registry.build({"flashinfer", "triton", false}, config);
    auto& linear = dynamic_cast<HybridLinearAttnBackend&>(*backend);
    require(linear.supports_mamba_verify_commit(), "hybrid linear backend exposes recurrent commit");
    require(gdn_count == 1 && qsa_count == 0, "wrap split full backends exactly once");
    require(dynamic_cast<Leaf&>(linear.backend_for_layer(0)).name == "gdn", "linear layer selection");
    require(dynamic_cast<HybridAttnBackend*>(&linear.backend_for_layer(1)), "full layer selection");
    for (const bool graph : {false, true}) {
      auto plan = linear.create_plan(graph);
      auto& full = dynamic_cast<HybridAttnBackend&>(linear.backend_for_layer(1));
      auto& selected = dynamic_cast<Leaf&>(full.target_verify_backend());
      require(&plan->backend() == &selected, "nested hybrid plan retains full leaf ownership");
      require(selected.trace == (graph ? "graph_plan," : "eager_plan,"),
              "nested hybrid forwards graph mode");
      require(dynamic_cast<Leaf&>(linear.backend_for_layer(0)).trace.empty(),
              "paged plan never initializes recurrent child");
      FullAttentionBatch bound;
      bound.backend = &linear;
      plan->bind(bound);
      require(bound.backend == &linear, "nested plan preserves layer dispatch");
      selected.trace.clear();
    }
    config.qsa = true;
    config.is_draft_worker = true;
    auto draft = registry.build({"flashinfer", "flashinfer", true}, config);
    auto& draft_linear = dynamic_cast<HybridLinearAttnBackend&>(*draft);
    require(qsa_count == 1 && dynamic_cast<Leaf&>(draft_linear.backend_for_layer(0)).name == "qsa", "QSA replacement and draft layer zero");
    ForwardBatch batch;
    batch.forward_mode = ForwardMode::DRAFT_EXTEND_V2;
    draft->init_forward_metadata(batch);
    require(dynamic_cast<Leaf&>(draft_linear.backend_for_layer(0)).trace == "out,in,", "draft full metadata order");
    require(dynamic_cast<Leaf&>(draft_linear.backend_for_layer(1)).trace.empty(), "draft skips linear metadata");
    const auto names = resolve_attention_backend_strs({"flashinfer", "triton", "", true, "flashinfer"});
    require(names.is_draft_override && names.prefill == "flashinfer" && names.decode == "flashinfer", "draft overrides split");
    const auto split = resolve_attention_backend_strs({"flashinfer", "triton", "", false, "unused"});
    require(!split.is_draft_override && split.prefill == "triton" && split.decode == "flashinfer", "per-mode override and base fallback");
    for (const auto* invalid : {"", "auto"}) {
      bool refused = false;
      try { (void)resolve_attention_backend_strs({invalid}); }
      catch (const std::invalid_argument&) { refused = true; }
      require(refused, "unimplemented platform default must not silently fall back");
    }
    config.use_mla_backend = true;
    bool refused_mla = false;
    try { (void)registry.build({"flashinfer", "flashinfer", false}, config); }
    catch (const std::invalid_argument&) { refused_mla = true; }
    require(refused_mla, "hybrid GDN with MLA must fail");
    Leaf leaf("test"), nested("nested");
    require(!leaf.supports_mamba_verify_commit(), "base no-op is not a recurrent commit capability");
    require(!has_forward_context(), "context starts empty");
    {
      ForwardContextScope scope({leaf});
      try { ForwardContextScope inner({nested}); throw 1; } catch (int) {}
      require(&get_attn_backend() == &leaf, "exception restores context");
      std::thread other([] { require(!has_forward_context(), "thread context leaked"); });
      other.join();
      RadixAttention layer(2, 3, 0.5, 1, 0, 4);
      batch.forward_mode = ForwardMode::EXTEND;
      auto q = at::zeros({2, 6});
      auto out = layer.forward(q, at::zeros({2, 3}), at::zeros({2, 4}), batch);
      require(out.data_ptr() == q.data_ptr(), "forward return");
      batch.forward_mode = ForwardMode::IDLE;
      out = layer.forward(q, {}, {}, batch);
      require(out.sizes() == at::IntArrayRef({2, 8}), "idle output uses value head dimension");
      require(leaf.trace == "extend,", "idle must not call backend kernels");
    }
    {
      ForwardBatch metadata;
      metadata.forward_mode = ForwardMode::EXTEND;
      metadata.batch_size = 3;
      metadata.seq_lens_cpu = {5, 9, 4};
      metadata.extend_seq_lens_cpu = {2, 3, 4};
      const auto extend = paged_attention_indptr(metadata);
      require(at::equal(extend.qo, at::tensor({0, 2, 5, 9}, at::kInt)), "ragged query indptr");
      require(at::equal(extend.kv, at::tensor({0, 5, 14, 18}, at::kInt)), "cached prefix KV indptr");
      require(extend.tokens == 9 && at::equal(extend.last, at::ones({3}, at::kInt)),
              "page-one last lengths and query count");
      const auto paged = paged_attention_indptr(metadata, 4);
      require(at::equal(paged.kv, at::tensor({0, 2, 5, 6}, at::kInt)) &&
              at::equal(paged.last, at::tensor({1, 1, 4}, at::kInt)), "page size controls KV metadata");
      metadata.forward_mode = ForwardMode::DECODE;
      metadata.extend_seq_lens_cpu.reset();
      metadata.seq_lens_cpu = {5, 9, 1};  // graph padding row
      const auto decode = paged_attention_indptr(metadata);
      require(at::equal(decode.qo, at::arange(4, at::kInt)) && decode.tokens == 3,
              "decode queries include padding rows");
      require(at::equal(decode.kv, at::tensor({0, 5, 14, 15}, at::kInt)), "decode padding has one KV token");
      const auto rejects = [&] {
        try { (void)paged_attention_indptr(metadata); }
        catch (const std::invalid_argument&) { return true; }
        return false;
      };
      metadata.seq_lens_cpu = {0, 9, 1};
      require(rejects(), "decode rejects a KV row shorter than its query");
      metadata.seq_lens_cpu = {std::numeric_limits<std::int32_t>::max(), 1, 1};
      require(rejects(), "KV indptr overflow rejected before narrowing");
      metadata.seq_lens_cpu = {5};
      require(rejects(), "missing host lengths rejected");
      metadata.seq_lens_cpu = {5, 9, 4};
      metadata.extend_seq_lens_cpu = {2, 3, 4};
      metadata.forward_mode = ForwardMode::TARGET_VERIFY;
      require(rejects(), "unmigrated verify metadata is explicit");
      auto spec = std::make_shared<NgramVerifyInput>();
      spec->draft_token_num = 12;
      metadata.spec_info = spec;
      metadata.extend_seq_lens_cpu.reset();
      metadata.seq_lens_cpu = {5, 0, 9};
      const auto verify = paged_attention_indptr(metadata);
      require(at::equal(verify.qo, at::tensor({0, 12, 24, 36}, at::kInt)) &&
              verify.tokens == 36, "verify query width comes from shared TreeSpecInput");
      require(at::equal(verify.kv, at::tensor({0, 17, 29, 50}, at::kInt)),
              "verify prefix lengths are widened exactly once");
      metadata.seq_lens_cpu = {std::numeric_limits<std::int32_t>::max(), 0, 1};
      require(rejects(), "verify prefix plus width overflow rejected");
      metadata.seq_lens_cpu = {-1, 0, 1};
      require(rejects(), "verify negative prefix rejected");
      metadata.seq_lens_cpu = {0, 0, 0};
      spec->draft_token_num = 0;
      require(rejects(), "verify nonpositive width rejected");
    }
    for (std::int64_t width : {1, 2, 3, 7, 32}) {
      for (const auto dtype : {at::kInt, at::kLong}) {
        auto qo = at::arange(5, dtype) * width;
        require(paged_attention_verify_q_len(qo, ForwardMode::TARGET_VERIFY) == width,
                "verify tile hint includes every request and graph padding row");
        require(paged_attention_verify_q_len(qo, ForwardMode::DRAFT_EXTEND_V2) == 0,
                "draft extend must not receive the verify tile hint");
      }
    }
    require(!has_forward_context(), "scope restores empty context");
    std::cout << "attention backend smoke passed\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
