#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/utils/json.h"
#include <fstream>
#include <ATen/Parallel.h>
#include <sstream>
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    at::set_num_threads(1);
    std::filesystem::path dir(argv[1]);
    std::ifstream file(dir / "cases.json");
    std::stringstream text; text << file.rdbuf();
    auto cases = json::parse(text.str());
    TorchCheckpoint tensors(dir);
    std::size_t checks = 0;
    double max_error = 0;
    for (const auto& c : cases.array()) {
      const auto id = std::to_string(c.at("id").integer());
      auto hidden = tensors.load(id + ".hidden");
      auto weight = tensors.load(id + ".weight");
      const auto mode = c.at("mode").string();
      const auto vocab = c.at("vocab").integer(), tp = c.at("tp").integer();
      LogitsProcessorConfig config{vocab};
      if (!c.at("scale").is_null()) config.logit_scale = c.at("scale").number();
      if (!c.at("cap").is_null()) config.final_logit_softcapping = c.at("cap").number();
      LogitsProcessor processor(config, nullptr, c.at("chunk").integer());
      ForwardBatch batch;
      batch.forward_mode = mode == "decode" ? ForwardMode::DECODE :
          mode == "verify" ? ForwardMode::TARGET_VERIFY : mode == "draft" ? ForwardMode::DRAFT_EXTEND_V2 :
          mode == "idle" ? ForwardMode::IDLE : ForwardMode::EXTEND;
      batch.capture_hidden_mode = CaptureHiddenMode::FULL;
      batch.extend_seq_lens = at::tensor({4,5,6}, at::kInt);
      batch.extend_seq_lens_cpu = std::vector<std::int32_t>{4,5,6};
      batch.return_logprob = mode == "logprob" || mode == "empty_logprob";
      batch.extend_logprob_start_lens_cpu = mode == "logprob" ?
          std::vector<std::int32_t>{0,5,3} : std::vector<std::int32_t>{4,5,6};
      batch.top_logprobs_nums = std::vector<std::int32_t>{2,12,10};
      batch.extend_input_logprob_token_ids_cpu = std::vector<std::int64_t>{};
      if (mode == "logprob") for (int i=0; i<7; ++i) batch.extend_input_logprob_token_ids_cpu->push_back(i % vocab);
      std::vector<std::unique_ptr<ParallelLMHead>> heads;
      for (int rank=0; rank<tp; ++rank) {
        VocabParallelOptions options;
        options.params_dtype = hidden.scalar_type();
        options.tp_group = {rank, tp};
        options.padding_size = 64 * tp;
        auto head = std::make_unique<ParallelLMHead>(vocab, 16, options);
        head->param("weight").data.copy_(weight.narrow(0, rank * weight.size(0)/tp, weight.size(0)/tp));
        heads.push_back(std::move(head));
      }
      std::vector<at::Tensor> seen;
      LogitsProcessor::LMHeads callbacks;
      for (std::size_t rank=0; rank<heads.size(); ++rank) callbacks.emplace_back(
          [&, rank](const at::Tensor& rows) {
            if (rank == 0) seen.push_back(rows);
            return heads[rank]->logits(rows);
          });
      auto out = processor.forward(hidden, LogitsMetadata::from_forward_batch(batch), callbacks,
          tp == 1 ? LogitsProcessor::Gather{} : LogitsProcessor::Gather{
          [&](const std::vector<at::Tensor>& shards) {
            for (const auto& shard : shards)
              if (shard.scalar_type() != hidden.scalar_type())
                throw std::runtime_error("LM-head gather changed dtype before communication");
            return at::cat(shards, 1);
          }});
      auto compare = [&](const at::Tensor& actual, const std::string& suffix) {
        auto expected = tensors.load(id + suffix);
        if (actual.sizes() != expected.sizes() ||
            !at::equal(actual, expected))
          throw std::runtime_error("case " + id + " mismatch " + suffix);
        if (actual.numel()) max_error = std::max(max_error, (actual - expected).abs().max().item<double>());
        ++checks;
      };
      compare(at::cat(seen), ".pruned");
      compare(out.next_token_logits, ".logits");
      compare(out.hidden_states, ".captured");
      if (mode == "logprob") {
        std::vector<float> values;
        for (const auto& row : out.input_token_logprobs) values.insert(values.end(), row.begin(), row.end());
        compare(at::tensor(values), ".logprobs");
        for (int seq : {0,2}) {
          std::vector<float> vals;
          std::vector<std::int64_t> ids;
          for (const auto& row : out.input_top_logprobs[seq]) for (const auto& [token, value] : row) {
            vals.push_back(value); ids.push_back(token);
          }
          auto shape = tensors.load(id+".top_val."+std::to_string(seq)).sizes().vec();
          compare(at::tensor(vals).view(shape), ".top_val."+std::to_string(seq));
          compare(at::tensor(ids).view(shape), ".top_idx."+std::to_string(seq));
        }
      }
    }
    // The packaged copy runs after gather and padding removal, before softcap;
    // its output owns storage even if the collective returns a reusable view.
    {
      LogitsProcessor p({.vocab_size=3, .final_logit_softcapping=2.0});
      auto buffer = at::arange(8, at::kBFloat16).reshape({2,4});
      bool copied = false;
      auto out = p._get_logits(at::zeros({2,1}),
          {[&](const at::Tensor&) { return buffer; }},
          [&](const std::vector<at::Tensor>& shards) { return shards.front(); },
          [&](const at::Tensor& gathered) {
            TORCH_CHECK(gathered.size(1) == 3 && gathered.scalar_type() == at::kBFloat16);
            copied = true;
            return gathered.to(at::kFloat);
          });
      auto expected = 2.0 * at::tanh(buffer.narrow(1,0,3).to(at::kFloat) / 2.0);
      buffer.zero_();
      TORCH_CHECK(copied && at::equal(out, expected), "logits copy order/ownership");
      ++checks;
    }
    int rejected = 0;
    auto reject = [&](auto fn) { try { fn(); } catch (const std::invalid_argument&) { ++rejected; return; }
      throw std::runtime_error("unsupported input accepted"); };
    for (int flag=0; flag<3; ++flag) reject([&] {
      LogitsProcessorConfig c{61}; c.enable_dp_attention=flag==0;
      c.enable_multi_item_scoring=flag==1; c.return_full_logits=flag==2; LogitsProcessor p(c);
    });
    LogitsProcessor p({61});
    for (auto mode : {ForwardMode::DLLM_EXTEND, ForwardMode::MIXED, ForwardMode::PREBUILT}) reject([&] {
      LogitsMetadata m; m.forward_mode=mode; (void)p.forward(at::empty({0,16}), m, {});
    });
    reject([&] { ForwardBatch b; b.return_hidden_states_before_norm=true; (void)LogitsMetadata::from_forward_batch(b); });
    reject([&] { ForwardBatch b; b.global_num_tokens_cpu=std::vector<std::int64_t>{1}; (void)LogitsMetadata::from_forward_batch(b); });
    reject([&] { LogitsMetadata m; m.capture_hidden_mode=CaptureHiddenMode::LAST; (void)p.forward(at::empty({0,16}),m,{}); });
    std::cout << "PASS " << cases.array().size() << " cases, " << checks << " comparisons, "
              << rejected << " rejections, max_abs_error=" << max_error << '\n';
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
