#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

// Compare the shared boundary with the previous target/DSpark operations,
// on each TP shard, using the checkpoint's actual vocabulary/hidden shape.
int main(int argc, char** argv) {
  if (argc != 4) return 2;
  try {
    using namespace qvac_grid;
    const auto config = DeepseekV4ModelConfig::from_model_directory(argv[1]);
    const auto manifest = KernelManifest::from_file(std::filesystem::path(argv[2]) / "manifest.json");
    const auto tp = std::stoll(argv[3]);
    config.validate_tensor_parallel(tp);
    const at::Device device(at::kCUDA, 0);
    const c10::cuda::CUDAGuard guard(device);
    auto package = std::make_shared<AotKernelPackage>(manifest, argv[2]);
    PackageKernels kernels(package, 0);
    DeepseekAotOps ops(*package, 0);
    at::manual_seed(1234);
    int checks = 0, graph_checks = 0;
    for (std::int64_t rank = 0; rank < tp; ++rank) {
      VocabParallelOptions options{.device=device, .tp_group={rank,tp}, .kernels=&kernels};
      VocabParallelEmbedding embedding(config.vocab_size, config.hidden_size, options);
      ParallelLMHead head(config.vocab_size, config.hidden_size, options);
      auto& weight = embedding.param("weight").data;
      weight.normal_(0, .01);
      head.param("weight").data = weight;
      const auto& s = embedding.shard_indices();
      auto ids = at::tensor({std::int64_t{0}, s.org_vocab_start_index,
          s.org_vocab_end_index-1, config.vocab_size-1}, at::kLong).to(device);
      auto legacy = ops.vocab_parallel_embedding(ids, weight,
          s.org_vocab_start_index, s.org_vocab_end_index, 0,
          config.vocab_size, config.vocab_size);
      TORCH_CHECK(at::equal(embedding.forward(ids), legacy), "target embedding");
      auto mask = ids.ge(s.org_vocab_start_index).logical_and(ids.lt(s.org_vocab_end_index));
      auto local = (ids-s.org_vocab_start_index).clamp(0, weight.size(0)-1);
      auto draft = weight.index_select(0,local).contiguous();
      draft.mul_(mask.unsqueeze(1).to(draft.scalar_type()));
      TORCH_CHECK(at::equal(embedding.forward(ids), draft), "DSpark embedding");
      for (int rows : {1,4,16}) {
        auto hidden = at::randn({rows,config.hidden_size}, weight.options());
        auto old_logits = at::matmul(hidden, weight.t());
        TORCH_CHECK(at::equal(head.logits(hidden), old_logits), "LM head");
        LogitsProcessor processor({.vocab_size=weight.size(0)});
        auto logits = processor._get_logits(hidden,
            {[&](const at::Tensor& h) { return head.logits(h); }}, {},
            [&](const at::Tensor& x) { return ops.cast_to_float32_logits(x.contiguous()); });
        TORCH_CHECK(at::equal(logits, ops.cast_to_float32_logits(old_logits)), "logits copy");
        ++checks;
      }
      // Exercise target decode and DSpark block shapes on replay, changing
      // graph inputs each time so a stale captured output cannot pass.
      for (int rows : {1,2,4,8,12,5,10,20,40,60}) {
        auto graph_ids = at::zeros({rows}, ids.options());
        auto hidden = at::empty({rows,config.hidden_size}, weight.options());
        hidden.normal_();
        LogitsProcessor processor({.vocab_size=weight.size(0)});
        at::Tensor embedded, logits;
        MultiDeviceCudaGraph graph({0});
        graph.capture([&] {
          embedded = embedding.forward(graph_ids);
          logits = processor._get_logits(hidden,
              {[&](const at::Tensor& h) { return head.logits(h); }}, {},
              [&](const at::Tensor& x) { return ops.cast_to_float32_logits(x.contiguous()); });
          return logits;
        }, true);
        for (int repeat = 0; repeat < 3; ++repeat) {
          graph_ids.copy_(at::randint(config.vocab_size, {rows}, ids.options()));
          hidden.normal_();
          graph.replay();
          graph.synchronize();
          auto expected_embedding = ops.vocab_parallel_embedding(graph_ids, weight,
              s.org_vocab_start_index, s.org_vocab_end_index, 0,
              config.vocab_size, config.vocab_size);
          TORCH_CHECK(at::equal(embedded, expected_embedding), "replayed target embedding");
          auto graph_mask = graph_ids.ge(s.org_vocab_start_index).logical_and(
              graph_ids.lt(s.org_vocab_end_index));
          auto graph_local = (graph_ids-s.org_vocab_start_index).clamp(0, weight.size(0)-1);
          auto expected_draft = weight.index_select(0,graph_local).contiguous();
          expected_draft.mul_(graph_mask.unsqueeze(1).to(expected_draft.scalar_type()));
          TORCH_CHECK(at::equal(embedded, expected_draft), "replayed DSpark embedding");
          auto expected_logits = ops.cast_to_float32_logits(at::matmul(hidden, weight.t()));
          TORCH_CHECK(at::equal(logits, expected_logits), "replayed LM head/logits copy");
          ++graph_checks;
        }
      }
    }
    std::cout << "PASS " << tp << " embedding shards, " << checks
              << " exact eager LM-head/logits cases, " << graph_checks
              << " exact graph replay cases\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
