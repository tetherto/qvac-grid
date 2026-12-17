#include "qvac_grid/speculative/ngram_verify.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"

#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace qvac_grid;
namespace {
// A recording target plan checks the production backend's CSR/mask dispatch
// without constructing another model runner or invoking attention itself.
class RecordingPlan final : public PagedAttentionPlan {
 public:
  using PagedAttentionPlan::PagedAttentionPlan;
  at::Tensor qo, kv, last, packed, mask_indptr;
  std::int64_t tokens = 0, plans = 0;
  bool graph = false;
  ForwardMode phase = ForwardMode::IDLE;
  void plan(const at::Tensor& q, const at::Tensor& k, const at::Tensor& l,
            std::int64_t n, ForwardMode mode, std::optional<std::int64_t>) override {
    phase = mode;
    qo = q; kv = k; last = l; tokens = n; ++plans;
  }
  void set_custom_mask(const at::Tensor& m, const at::Tensor& p) override {
    packed = m; mask_indptr = p;
  }
 protected:
  void bind_wrapper(FullAttentionBatch&) const override {}
};
class RecordingBackend final : public PagedAttentionBackend {
 public:
  using PagedAttentionBackend::PagedAttentionBackend;
  at::ScalarType index_dtype() const override { return at::kInt; }
  std::unique_ptr<PagedAttentionPlan> create_plan(bool graph) override {
    auto plan = std::make_unique<RecordingPlan>(*this);
    plan->graph = graph;
    return plan;
  }
 protected:
  void run(const at::Tensor&, const at::Tensor&, const at::Tensor&, const RadixAttention&,
           const PagedAttentionForwardArgs&) const override {}
};
}  // namespace
int main(int argc, char** argv) {
  if (argc != 3) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const auto device = at::Device(at::kCUDA, 0);
    const auto root = std::filesystem::path(argv[1]);
    const auto path = std::filesystem::path(argv[2]);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(path / "manifest.json"), path);
    PackageKernels kernels(package, 0);
    TorchCheckpoint tensors(root);
    std::ifstream file(root / "cases.json");
    std::stringstream text;
    text << file.rdbuf();
    const auto cases = json::parse(text.str());
    std::map<std::int64_t, std::unique_ptr<NgramVerifyBuffers>> buffers;
    std::map<std::pair<std::int64_t, std::string>, const void*> addresses;
    std::size_t checks = 0;
    for (const auto& row : cases.array()) {
      const auto id = row.at("id").string();
      const auto width = row.at("width").integer();
      auto& storage = buffers[width];
      if (!storage) storage = std::make_unique<NgramVerifyBuffers>(kernels, device, 4, width);
      const auto load = [&](const std::string& key) { return tensors.load(id + "." + key); };
      const auto seq_lens = load("seq_lens");
      const std::vector<std::int64_t> lengths(seq_lens.const_data_ptr<std::int64_t>(),
          seq_lens.const_data_ptr<std::int64_t>() + seq_lens.numel());
      auto prefix = storage->prefix_masks(lengths);
      const auto token_tensor = load("proposal_tokens");
      const auto mask_tensor = load("proposal_mask");
      NgramCorpusResult proposals;
      proposals.tokens.assign(token_tensor.const_data_ptr<std::int32_t>(),
          token_tensor.const_data_ptr<std::int32_t>() + token_tensor.numel());
      proposals.mask.assign(mask_tensor.const_data_ptr<std::uint8_t>(),
          mask_tensor.const_data_ptr<std::uint8_t>() + mask_tensor.numel());
      const auto verify = storage->prepare(proposals, seq_lens.to(device), prefix);
      const auto compare = [&](const at::Tensor& actual, const std::string& key,
                               bool stable = true) {
        const auto expected = load(key);
        if (actual.scalar_type() != expected.scalar_type() || !at::equal(actual.cpu(), expected))
          throw std::runtime_error("NGRAM verify differs from T: " + id + "." + key);
        if (stable) {
          auto [it, inserted] = addresses.try_emplace({width, key}, actual.const_data_ptr());
          if (!inserted && it->second != actual.const_data_ptr())
            throw std::runtime_error("NGRAM preallocated buffer was replaced: " + key);
        }
        ++checks;
      };
      compare(verify.draft_token, "draft_token");
      compare(verify.positions, "positions");
      compare(verify.retrieve_index, "retrieve_index");
      compare(verify.retrieve_next_token, "retrieve_next_token");
      compare(verify.retrieve_next_sibling, "retrieve_next_sibling");
      compare(verify.custom_mask, "custom_mask", false);
      PagedAttentionGeometry geometry{"unused", device, 1, 1, 128, 1};
      geometry.req_to_token = load("req_to_token").to(device);
      RecordingBackend backend(kernels, geometry);
      backend.init_cuda_graph_state(4, 4 * width);
      const RecordingPlan* eager_plan = nullptr;
      for (const bool graph : {false, true, false}) {
        for (const bool padded : {false, true}) {
          ForwardBatch batch;
          batch.forward_mode = ForwardMode::TARGET_VERIFY;
          batch.device = device;
          batch.batch_size = seq_lens.numel();
          batch.seq_lens = seq_lens.to(device);
          batch.seq_lens_cpu = lengths;
          batch.seq_lens_sum = seq_lens.sum().item<std::int64_t>();
          batch.req_pool_indices = load("req_pool_indices").to(device);
          batch.can_run_decode_cuda_graph = graph;
          auto input = std::make_shared<NgramVerifyInput>(verify);
          const auto original = verify.custom_mask.clone();
          if (padded) input->custom_mask = verify.custom_mask.slice(0, 0, -width);
          batch.spec_info = input;
          batch.input_ids = verify.draft_token;
          batch.positions = verify.positions;
          batch.out_cache_loc = at::arange(verify.draft_token.numel(), verify.draft_token.options());
          backend.init_forward_metadata(batch);
          batch.mark_forward_metadata_ready();
          const auto target = speculative_full_attention_batch(batch, backend);
          if (target.backend != &backend || !target.out_cache_loc.is_same(batch.out_cache_loc) ||
              !target.positions.is_same(verify.positions) || target.num_tokens != batch.batch_size * width)
            throw std::runtime_error("target forward did not retain generic verify inputs");
          const auto slots = at::arange(batch.batch_size, batch.seq_lens.options().dtype(at::kInt)) + 7;
          const auto scratch = at::arange(batch.batch_size, slots.options());
          const auto recurrent = GatedDeltaBatch::target_verify_batch(batch, slots, scratch);
          compare(recurrent.query_start_loc, "csr_qo_indptr", false);
          compare(recurrent.retrieve_next_token, "retrieve_next_token", false);
          compare(recurrent.retrieve_next_sibling, "retrieve_next_sibling", false);
          if (!recurrent.cache_indices.is_same(slots) || !recurrent.intermediate_indices.is_same(scratch))
            throw std::runtime_error("target verify replaced working/scratch row ownership");
          const auto name = padded ? "padded_" : "csr_";
          compare(input->attn_args.kv_indices.narrow(0, 0, load(std::string(name) + "kv_indices").numel()),
                  std::string(name) + "kv_indices", false);
          compare(input->attn_args.kv_indptr, std::string(name) + "kv_indptr", false);
          compare(input->attn_args.qo_indptr, std::string(name) + "qo_indptr", false);
          compare(input->attn_args.custom_mask, std::string(name) + "custom_mask", false);
          const auto& plan = dynamic_cast<const RecordingPlan&>(backend.active_plan());
          compare(plan.qo.to(device), std::string(name) + "qo_indptr", false);
          compare(plan.kv.to(device), std::string(name) + "kv_indptr", false);
          compare(plan.packed.narrow(0, 0, load(std::string(name) + "packed_mask").numel()),
                  std::string(name) + "packed_mask", false);
          compare(plan.mask_indptr, std::string(name) + "mask_indptr", false);
          if (!at::equal(original, verify.custom_mask) || plan.graph != graph ||
              plan.phase != ForwardMode::TARGET_VERIFY ||
              plan.tokens != batch.batch_size * width ||
              !at::equal(plan.last, at::ones({batch.batch_size}, at::kInt)))
            throw std::runtime_error("target verify plan phase/padding/mask ownership differs");
          if (!graph) {
            if (eager_plan && eager_plan != &plan)
              throw std::runtime_error("target verify eager plan was not reused");
            eager_plan = &plan;
          }
        }
      }
      const auto* last_verify_plan = &backend.active_plan();
      for (const bool graph : {false, true}) {
        ForwardBatch ordinary;
        ordinary.forward_mode = ForwardMode::DECODE;
        ordinary.batch_size = seq_lens.numel();
        ordinary.seq_lens_cpu.assign(ordinary.batch_size, 1);
        ordinary.can_run_decode_cuda_graph = graph;
        backend.init_forward_metadata(ordinary);
        const auto& plan = dynamic_cast<const RecordingPlan&>(backend.active_plan());
        if (&plan == last_verify_plan || plan.packed.defined() || plan.mask_indptr.defined() ||
            plan.phase != ForwardMode::DECODE || plan.tokens != ordinary.batch_size)
          throw std::runtime_error("verify custom mask contaminated ordinary target planning");
      }
    }
    std::cout << cases.array().size() << " NGRAM verify cases, " << checks
              << " exact T tensor comparisons; preallocated buffers reused\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
