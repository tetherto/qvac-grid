#include "qvac_grid/speculative/ngram_generation.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 3) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const auto device = at::Device(at::kCUDA, 0);
    const auto root = std::filesystem::path(argv[1]), path = std::filesystem::path(argv[2]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(path / "manifest.json"), path);
    PackageKernels kernels(package, 0);
    TorchCheckpoint tensors(root);
    std::ifstream file(root / "cases.json");
    std::stringstream text; text << file.rdbuf();
    const auto cases = json::parse(text.str());
    std::size_t checks = 0, forwards = 0;
    for (const auto& scenario : cases.array()) {
      NgramCorpusOptions options;
      options.draft_token_num = scenario.at("width").integer();
      options.max_trie_depth = 32;
      options.max_bfs_breadth = 8;
      options.capacity = 10000;
      options.match_type = scenario.at("match_type").string();
      const auto table = at::arange(5 * 256, at::TensorOptions().device(device).dtype(at::kLong)).view({5, 256});
      const json::Value* action = nullptr;
      std::vector<std::string> events;
      const auto load = [&](const std::string& key) { return tensors.load(action->at("id").string() + "." + key); };
      const auto compare = [&](const at::Tensor& value, const std::string& key) {
        if (!at::equal(value.cpu(), load(key))) throw std::runtime_error("NGRAM generation differs from T: " + action->at("id").string() + "." + key);
        ++checks;
      };
      NgramTargetHooks hooks;
      hooks.prepare_mamba_track = [&](auto&) { events.push_back("prepare"); };
      hooks.forward = [&](ForwardBatch& f, bool verify, const SamplingBatchInfo*) {
        events.push_back(verify ? "verify" : "ordinary");
        if (verify) {
          const auto input = std::dynamic_pointer_cast<NgramVerifyInput>(f.spec_info);
          if (!input || f.forward_mode != ForwardMode::TARGET_VERIFY || f.forward_metadata_ready)
            throw std::runtime_error("NGRAM target did not receive unplanned verify metadata");
          compare(f.input_ids, "draft_token"); compare(f.out_cache_loc, "out_cache_loc");
          compare(input->positions, "positions"); compare(input->custom_mask, "custom_mask");
          compare(input->retrieve_index, "retrieve_index");
          compare(input->retrieve_next_token, "retrieve_next_token");
          compare(input->retrieve_next_sibling, "retrieve_next_sibling");
          if (action->at("fail").boolean()) throw std::runtime_error("injected target failure");
        }
        NgramTargetResult result;
        result.output.logits_output.next_token_logits = load("logits").to(device);
        result.output.can_run_graph = true;
        if (!verify) result.next_token_ids = load("ordinary_predict").to(device);
        return result;
      };
      hooks.commit_mamba_states = [&](auto&, const auto& lens, const auto& indices, auto width) {
        events.push_back("mamba"); compare(lens, "accept_lens"); compare(indices, "accept_index");
        if (width != static_cast<std::int64_t>(options.draft_token_num)) throw std::runtime_error("wrong recurrent verify width");
      };
      hooks.move_accept_tokens = [&](auto&, const auto& indices, const auto& counts) {
        events.push_back("move"); compare(indices, "accept_index"); compare(counts + 1, "accept_lens");
      };
      hooks.compute_logprobs = [&](auto&, auto&, const auto& predict, const auto& indices,
                                  const SamplingBatchInfo*) {
        events.push_back("logprobs"); compare(predict, "predict"); compare(indices, "accept_index");
      };
      NGRAMWorker worker(options, kernels, device, 4, table, nullptr, std::move(hooks));
      NgramTokens seed;
      for (std::int32_t i = 1; i < 80; ++i) seed.push_back(i);
      worker.corpus().batch_put({seed, seed});
      for (const auto& row : scenario.at("actions").array()) {
        action = &row; events.clear();
        std::vector<std::vector<std::int64_t>> inputs, outputs;
        for (const auto& req : row.at("requests").array()) {
          inputs.emplace_back(); outputs.emplace_back();
          for (const auto& n : req.at("input").array()) inputs.back().push_back(n.integer());
          for (const auto& n : req.at("output").array()) outputs.back().push_back(n.integer());
        }
        std::vector<NgramRequestView> requests;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
          const auto& r = row.at("requests").array()[i];
          requests.push_back({r.at("id").string(), inputs[i], outputs[i], static_cast<std::size_t>(r.at("inflight").integer())});
        }
        const auto mode = row.at("mode").string();
        ForwardBatch forward;
        forward.forward_mode = mode == "decode" ? ForwardMode::DECODE : mode == "idle" ? ForwardMode::IDLE : ForwardMode::EXTEND;
        forward.batch_size = requests.size(); forward.device = device;
        forward.seq_lens = load("seq_lens").to(device);
        const auto lens = load("seq_lens");
        forward.seq_lens_cpu.assign(lens.const_data_ptr<std::int64_t>(), lens.const_data_ptr<std::int64_t>() + lens.numel());
        forward.req_pool_indices = load("req_pool_indices").to(device);
        forward.return_logprob = row.at("logprob").boolean();
        forward.forward_metadata_ready = true;
        NgramVerifyInput previous;
        previous.draft_token_num = options.draft_token_num;
        previous.accept_tokens = load("previous_tokens").to(device);
        previous.accept_lens = load("previous_lens").to(device);
        bool grammar_resolved = false;
        try {
          auto result = worker.forward_batch_generation({forward, requests, &previous, nullptr, [&] {
            TORCH_CHECK(!events.empty() && events.back() == "verify",
                "NGRAM grammar barrier must follow target verification");
            grammar_resolved = true;
          }}, [&](const auto& published) {
            events.push_back("publish"); compare(published, "new_seq_lens");
          });
          if (row.at("fail").boolean()) throw std::runtime_error("target failure was swallowed");
          TORCH_CHECK(grammar_resolved == (mode == "decode"),
              "NGRAM grammar barrier ran outside successful decode");
          compare(result.next_token_ids, "next_token_ids"); compare(result.accept_lens, "accept_lens");
          compare(result.new_seq_lens, "new_seq_lens");
          compare(result.next_draft_input.accept_tokens, "accept_tokens");
          compare(result.next_draft_input.accept_lens, "accept_lens");
          if (!result.output.can_run_graph || result.speculative_num_draft_tokens != static_cast<std::int64_t>(options.draft_token_num))
            throw std::runtime_error("target graph status or draft budget was lost");
          if (forward.forward_mode != (mode == "decode" ? ForwardMode::DECODE : mode == "idle" ? ForwardMode::IDLE : ForwardMode::EXTEND))
            throw std::runtime_error("NGRAM did not preserve/restore the forward mode");
        } catch (const std::runtime_error& error) {
          if (!row.at("fail").boolean() || std::string(error.what()) != "injected target failure") throw;
        }
        std::vector<std::string> expected;
        for (const auto& e : row.at("events").array()) expected.push_back(e.string());
        if (events != expected) throw std::runtime_error("NGRAM target/commit/publish order differs from T");
        ++forwards;
      }
      worker.corpus().synchronize();
      worker.clear_cache_pool();
    }
    std::cout << forwards << " NGRAM forward lifecycles / " << checks << " exact T tensor checks pass\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
