// Qwen4Exp attention-DP geometry (under --attn-dp-size):
// QSA KV heads and GDN state follow the attention-TP partition, decode graph
// buckets are attention-TP multiples (get_cuda_graph_batch_size_alignment),
// TP2/DP2 leaves one attention rank per shard, and TP4 replicates the QSA KV
// heads. CPU only.
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/models/qwen4_exp/qwen_decode_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_dp_rows.h"
#include "qvac_grid/models/qwen4_exp/qwen_executable_model.h"
#include "qvac_grid/distributed/parallel_topology.h"
#include "qvac_grid/speculative/speculative_model.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
}  // namespace

int main() {
  try {
    using namespace qvac_grid;
    QwenModelConfig config;
    config.num_hidden_layers = 4;
    config.layer_types = {"linear_attention", "linear_attention", "linear_attention",
                          "full_attention"};
    config.ple_layer_ids = {1};  // one-based: layer 0
    config.hidden_size = 2560;
    config.hc_count = 4;
    config.num_attention_heads = 32;
    config.num_key_value_heads = 2;
    config.head_dim = 256;
    config.indexer_kv_heads = 1;
    config.indexer_head_dim = 128;
    config.indexer_compress_ratio = 4;
    config.linear_num_key_heads = 16;
    config.linear_num_value_heads = 32;
    config.linear_key_head_dim = 128;
    config.linear_value_head_dim = 128;
    config.linear_conv_kernel_dim = 4;
    config.ple_conv_kernel_size = 4;

    // TP2/DP2: attention TP 1 per shard; TP2 without DP: attention TP 2.
    const ParallelTopology dp2(2, 2, 2);
    require(dp2.attn_tp_size() == 1 && dp2.attn_dp_rank(1) == 1 && dp2.attn_tp_rank(1) == 0,
            "TP2/DP2 attention geometry");
    const auto shard = QwenExecutableModel::memory_layout(config, dp2.attn_tp_size(), 0);
    const auto tp = QwenExecutableModel::memory_layout(config, 2, 0);
    require(shard.attention_layers.size() == 1 && tp.attention_layers.size() == 1,
            "one QSA layer");
    require(shard.attention_layers.front().kv_heads == 2 &&
                tp.attention_layers.front().kv_heads == 1,
            "QSA KV heads per attention rank");
    require(shard.kv_head_dim == 512 && tp.kv_head_dim == 256, "QSA flat KV row per attention rank");
    require(shard.gated_delta_value_heads == 32 && tp.gated_delta_value_heads == 16,
            "GDN value heads per attention rank");
    require(shard.gated_delta_conv_width == 2 * tp.gated_delta_conv_width,
            "GDN convolution width per attention rank");
    require(shard.extra_state_width == tp.extra_state_width && shard.extra_state_layers == 1,
            "PLE history is replicated");

    // TP4: KV heads replicate (one per rank, as QKVParallelLinear); TP4/DP2
    // keeps the TP2 attention geometry and TP4/DP4 the attention-TP-1 one.
    const ParallelTopology tp4dp2(4, 2, 4);
    const ParallelTopology tp4dp4(4, 4, 4);
    require(tp4dp2.attn_tp_size() == 2 && tp4dp2.attn_dp_rank(3) == 1 &&
                tp4dp2.attn_tp_rank(3) == 1 && tp4dp4.attn_tp_size() == 1,
            "TP4 attention-DP geometry");
    const auto tp4 = QwenExecutableModel::memory_layout(config, 4, 0);
    require(tp4.attention_layers.front().kv_heads == 1 && tp4.kv_head_dim == 256 &&
                tp4.gated_delta_value_heads == 8,
            "TP4 rank-local QSA/GDN geometry");
    const auto tp4_shard2 = QwenExecutableModel::memory_layout(config, tp4dp2.attn_tp_size(), 0);
    const auto tp4_shard4 = QwenExecutableModel::memory_layout(config, tp4dp4.attn_tp_size(), 0);
    require(tp4_shard2.kv_head_dim == tp.kv_head_dim &&
                tp4_shard2.gated_delta_value_heads == tp.gated_delta_value_heads &&
                tp4_shard4.kv_head_dim == shard.kv_head_dim &&
                tp4_shard4.gated_delta_value_heads == shard.gated_delta_value_heads,
            "TP4/DP shards reuse the TP2 and attention-TP-1 geometry");

    // Decode graph buckets: attention-TP multiples within the worker's pool.
    const auto aligned = make_qwen_decode_graph_config(8, "1,2,3,4,5,6,7,8", 1, 2).batch_sizes;
    require(aligned == std::vector<std::int64_t>({2, 4, 6, 8}), "attention-TP aligned buckets");
    const auto worker = make_qwen_decode_graph_config(4, "1,2,3,4,5,6,7,8", 1, 1).batch_sizes;
    require(worker == std::vector<std::int64_t>({1, 2, 3, 4}), "per-worker bucket cap");

    // NEXTN buckets: TARGET_VERIFY aligns bs x width to attention TP; draft and
    // draft extend align request rows.
    const auto width3 = make_qwen_decode_graph_config(8, "1,2,3,4,5,6,7,8", 3, 2);
    require(width3.batch_sizes == std::vector<std::int64_t>({2, 4, 6, 8}) &&
                width3.verify_batch_sizes == width3.batch_sizes,
            "width-3 verify buckets at attention TP 2");
    const auto width4 = make_qwen_decode_graph_config(8, "1,2,3,4,5,6,7,8", 4, 2);
    require(width4.batch_sizes == std::vector<std::int64_t>({2, 4, 6, 8}) &&
                width4.verify_batch_sizes ==
                    std::vector<std::int64_t>({1, 2, 3, 4, 5, 6, 7, 8}),
            "width-4 verify buckets at attention TP 2");
    const auto dp1 = make_qwen_decode_graph_config(8, "1,2,3,4,5,6,7,8", 3, 1);
    require(dp1.verify_batch_sizes == dp1.batch_sizes && dp1.batch_sizes.size() == 8,
            "attention DP 1 keeps one bucket list");
    // An odd shard limit at attention TP 2 (TP4 DP2, 6 requests): the
    // largest bucket is the aligned capacity 4, which the verify rows cover.
    const auto odd = make_qwen_decode_graph_config(3, "1,2,3,4,5,6,7,8", 3, 2);
    require(odd.verify_batch_sizes == std::vector<std::int64_t>({2, 4}) &&
                odd.batch_sizes == std::vector<std::int64_t>({2, 4}) &&
                qwen_speculative_verify_rows(3, 2) == 4 &&
                qwen_speculative_verify_rows(4, 2) == 4 &&
                qwen_speculative_verify_rows(3, 1) == 3,
            "speculative verify rows cover the aligned graph capacity");

    // A speculative phase's MLP-synchronized rows (qwen_dp_phase_batch):
    // TP4/DP4, one request on shard 0, verify width 3.
    for (const std::int64_t rank : {0, 1}) {
      QwenDpAttention dp;
      dp.config = DpAttentionConfig{tp4dp4, rank, config.hidden_size};
      dp.config.speculative = true;
      dp.config.hybrid_ssm = true;
      const SpeculativeDpStep step{{1, 0, 0, 0}, {1, 0, 0, 0}, false, false};
      const auto requests = rank == 0 ? 1 : 0;
      const auto verify = qwen_dp_phase_batch(dp, step, at::kCPU, ForwardMode::TARGET_VERIFY, 3,
                                              false, requests);
      require(verify.global_num_tokens_cpu && verify.global_num_tokens_cpu->size() == 4 &&
                  verify.original_num_tokens && *verify.original_num_tokens == 3 * requests &&
                  verify.input_ids.size(0) >= 3 * requests &&
                  verify.input_ids.size(0) % 3 == 0,
              "verify phase rows of width 3");
      // A hybrid-SSM target relabels an idle shard's verify to TARGET_VERIFY;
      // draft inputs stay IDLE.
      require(verify.forward_mode == ForwardMode::TARGET_VERIFY &&
                  verify.original_forward_mode.has_value() == (requests == 0),
              "idle verify runs TARGET_VERIFY on a hybrid target");
      const auto extend = qwen_dp_phase_batch(dp, step, at::kCPU, ForwardMode::DRAFT_EXTEND_V2,
                                              3, true, requests);
      require(is_idle(extend.forward_mode) == (requests == 0) && !extend.original_forward_mode,
              "draft extend keeps IDLE");
      const auto draft = qwen_dp_phase_batch(dp, step, at::kCPU, ForwardMode::DECODE, 1, true,
                                             requests);
      require(draft.input_ids.size(0) >= requests && is_idle(draft.forward_mode) == (requests == 0),
              "draft decode rows of width 1");
    }
    std::cout << "Qwen4Exp attention-DP geometry pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
