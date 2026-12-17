#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include <iostream>
#include <set>
using namespace qvac_grid;
int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--mapping") {
      for (const auto &row : qwen3_5_stacked_params_mapping()) {
        std::cout << row.param_name << ' ' << row.weight_name << ' ';
        if (auto p = std::get_if<std::string>(&row.shard_id))
          std::cout << *p;
        if (auto p = std::get_if<std::int64_t>(&row.shard_id))
          std::cout << *p;
        if (auto p = std::get_if<std::vector<std::int64_t>>(&row.shard_id)) {
          for (std::size_t i = 0; i < p->size(); ++i)
            std::cout << (i ? "," : "") << p->at(i);
        }
        std::cout << '\n';
      }
      return 0;
    }
    if (argc != 2)
      throw std::runtime_error("usage: MODEL or --mapping");
    bool quantized_rejected = false;
    try {
      qwen_check_unquantized_source("test.q_proj.weight", "F8_E4M3");
    } catch (const std::invalid_argument &error) {
      quantized_rejected =
          std::string(error.what()).find("test.q_proj.weight") !=
          std::string::npos;
    }
    if (!quantized_rejected)
      throw std::runtime_error("unquantized loader accepted raw FP8");
    TorchCheckpoint checkpoint(argv[1]);
    const auto config = QwenModelConfig::from_model_directory(argv[1]);
    std::string gdn, qsa, shared, draft;
    for (const auto &name : checkpoint.tensor_names()) {
      if (name.ends_with("linear_attn.in_proj_qkv.weight") && gdn.empty())
        gdn = name.substr(0, name.size() -
                                 std::string("in_proj_qkv.weight").size());
      if (name.ends_with("self_attn.q_proj.weight")) {
        auto prefix =
            name.substr(0, name.size() - std::string("q_proj.weight").size());
        if (name.starts_with("mtp."))
          draft = prefix;
        else if (qsa.empty())
          qsa = prefix;
      }
      if (name.ends_with("mlp.shared_expert.gate_proj.weight") &&
          shared.empty())
        shared = name.substr(0, name.size() -
                                    std::string("gate_proj.weight").size());
    }
    if (gdn.empty() || qsa.empty() || shared.empty() || draft.empty())
      throw std::runtime_error("checkpoint lacks a Qwen4Exp projection family");
    std::size_t count = 0;
    for (const auto tp : {2, 8})
      for (int rank = 0; rank < tp; ++rank) {
        for (const bool mtp : {false, true}) {
          ModelWeights weights;
          weights.name_mapper = [mtp](std::string n) {
            return qwen3_5_parameter_name(n, mtp);
          };
          std::set<std::string> names;
          std::map<std::string, at::Tensor> expected;
          auto source = [&](const std::string &n) {
            names.insert(n);
            return checkpoint.view(n);
          };
          auto shard = [&](const std::string &n, int dim) {
            auto t = source(n);
            return t.narrow(dim, rank * (t.size(dim) / tp), t.size(dim) / tp);
          };
          auto record = [&](const std::string &n, at::Tensor t) {
            expected[weights.name_mapper(n)] = t.contiguous();
          };
          LinearOptions opts{.bias = false, .tp_group = {rank, tp}};
          const auto prefix = mtp ? draft : qsa;
          auto qkv = std::make_shared<QKVParallelLinear>(
              config.hidden_size, config.head_dim,
              2 * config.num_attention_heads, config.num_key_value_heads, opts);
          qwen_register_linear(weights, qkv, prefix + "qkv_proj");
          const auto kv_rank = rank / (tp / config.num_key_value_heads);
          auto k = source(prefix + "k_proj.weight"),
               v = source(prefix + "v_proj.weight");
          record(
              prefix + "qkv_proj.weight",
              at::cat({shard(prefix + "q_proj.weight", 0),
                       k.narrow(0, kv_rank * config.head_dim, config.head_dim),
                       v.narrow(0, kv_rank * config.head_dim, config.head_dim)},
                      0));
          auto output_opts = opts;
          output_opts.prefix = prefix + "o_proj";
          auto output = qwen_load_linear(checkpoint, std::make_shared<RowParallelLinear>(
              config.num_attention_heads * config.head_dim, config.hidden_size,
              output_opts, true, false), &weights);
          record(prefix + "o_proj.weight", shard(prefix + "o_proj.weight", 1));
          for (const auto *suffix : {"q_norm.weight", "k_norm.weight"}) {
            qwen_weight_parameter(checkpoint, prefix + suffix, at::kCPU,
                                  &weights);
            record(prefix + suffix, source(prefix + suffix));
          }
          if (!mtp) {
            const auto K =
                config.linear_num_key_heads * config.linear_key_head_dim;
            const auto V =
                config.linear_num_value_heads * config.linear_value_head_dim;
            auto packed = std::make_shared<MergedColumnParallelLinear>(
                config.hidden_size, std::vector<std::int64_t>{K, K, V, V},
                opts);
            bind_packed_weight_loaders(*packed);
            qwen_register_linear(weights, packed, gdn + "in_proj_qkvz");
            auto old = source(gdn + "in_proj_qkv.weight");
            record(gdn + "in_proj_qkvz.weight",
                   at::cat({old.narrow(0, rank * K / tp, K / tp),
                            old.narrow(0, K + rank * K / tp, K / tp),
                            old.narrow(0, 2 * K + rank * V / tp, V / tp),
                            shard(gdn + "in_proj_z.weight", 0)},
                           0));
            auto ba = std::make_shared<MergedColumnParallelLinear>(
                config.hidden_size,
                std::vector<std::int64_t>(2, config.linear_num_value_heads),
                opts);
            qwen_register_linear(weights, ba, gdn + "in_proj_ba");
            record(gdn + "in_proj_ba.weight",
                   at::cat({shard(gdn + "in_proj_b.weight", 0),
                            shard(gdn + "in_proj_a.weight", 0)},
                           0));
            qwen_weight_shard(checkpoint, gdn + "A_log", at::kCPU, &weights, 0,
                              rank, tp, at::kFloat);
            record(gdn + "A_log", shard(gdn + "A_log", 0).to(at::kFloat));
            qwen_weight_shard(checkpoint, gdn + "dt_bias", at::kCPU, &weights,
                              0, rank, tp);
            record(gdn + "dt_bias", shard(gdn + "dt_bias", 0));
            auto original =
                source(gdn + "conv1d.weight").reshape({2 * K + V, -1});
            auto conv = at::empty({(2 * K + V) / tp, original.size(1)},
                                  original.options());
            weights.add(gdn + "conv1d.weight", conv,
                        gdn_conv_weight_loader({K, K, V}, rank, tp));
            record(gdn + "conv1d.weight",
                   at::cat({original.narrow(0, rank * K / tp, K / tp),
                            original.narrow(0, K + rank * K / tp, K / tp),
                            original.narrow(0, 2 * K + rank * V / tp, V / tp)},
                           0));
            const auto intermediate =
                checkpoint.tensor_info(shared + "gate_proj.weight").shape.at(0);
            auto mlp = std::make_shared<MergedColumnParallelLinear>(
                config.hidden_size, std::vector<std::int64_t>(2, intermediate),
                opts);
            qwen_register_linear(weights, mlp, shared + "gate_up_proj");
            record(shared + "gate_up_proj.weight",
                   at::cat({shard(shared + "gate_proj.weight", 0),
                            shard(shared + "up_proj.weight", 0)},
                           0));
            qwen_weight_shard(checkpoint, shared + "down_proj.weight", at::kCPU,
                              &weights, 1, rank, tp);
            record(shared + "down_proj.weight",
                   shard(shared + "down_proj.weight", 1));
          }
          // Replicated QSA, PLE and HC fusion parameters use the same
          // registered/eager LinearBase loaders as production.
          std::vector<std::shared_ptr<ReplicatedLinear>> projections;
          auto replicated = [&](const std::string &module, std::int64_t input,
                                std::int64_t output) {
            auto options = opts;
            options.tp_group = {};
            options.prefix = module;
            auto layer = qwen_load_linear(checkpoint,
                std::make_shared<ReplicatedLinear>(input, output, options), &weights);
            record(module + ".weight", source(module + ".weight"));
            projections.push_back(std::move(layer));
          };
          replicated(prefix + "indexer.index_qk_proj", config.hidden_size,
              (config.indexer_n_heads + config.indexer_kv_heads) * config.indexer_head_dim);
          if (mtp) {
            replicated("mtp.fc_embedding", config.hidden_size, config.hidden_size);
            replicated("mtp.fc_hidden", config.hidden_size, config.hidden_size);
          } else {
            for (auto layer_id : config.ple_layer_ids) {
              const auto ple_prefix = "model.language_model.layers." + std::to_string(layer_id - 1) + ".ple.";
              replicated(ple_prefix + "key_proj", config.ple_embed_dim,
                  config.hidden_size * config.hc_count);
              replicated(ple_prefix + "value_proj", config.ple_embed_dim, config.hidden_size);
            }
          }
          qwen4_exp_load_weights(
              weights,
              [&](auto &&visit) {
                // Reversed checkpoint order covers the packed-loader arrival
                // order.
                for (auto it = names.rbegin(); it != names.rend(); ++it)
                  visit(*it, [&] { return checkpoint.view(*it); });
                visit("model.layers.0.mlp.experts.0.gate_proj.weight", [] {
                  throw std::runtime_error("expert tensor read");
                  return at::Tensor();
                });
              },
              mtp);
          for (const auto &layer : projections) {
            auto options = opts;
            options.tp_group = {};
            options.prefix = layer->prefix();
            auto eager = qwen_load_linear(checkpoint,
                std::make_shared<ReplicatedLinear>(layer->input_size(), layer->output_size(), options), nullptr);
            const auto input = at::arange(2 * layer->input_size(), at::TensorOptions().dtype(at::kFloat))
                .remainder(13).sub(6).to(at::kBFloat16).view({2, layer->input_size()});
            const auto want = at::linear(input, source(layer->prefix() + ".weight"));
            if (!at::equal(layer->forward(input), want) || !at::equal(eager->forward(input), want))
              throw std::runtime_error("projection forward mismatch: " + layer->prefix());
          }
          for (const auto &[name, want] : expected) {
            const auto got = weights.parameters.at(name)->data.contiguous();
            if (got.scalar_type() != want.scalar_type() ||
                got.sizes() != want.sizes() ||
                !at::equal(got.view(at::kByte), want.view(at::kByte)))
              throw std::runtime_error("mismatch: " + name);
            std::uint64_t hash = 14695981039346656037ULL;
            const auto *bytes =
                static_cast<const unsigned char *>(got.const_data_ptr());
            for (std::int64_t i = 0; i < got.numel() * got.element_size();
                 ++i) {
              hash ^= bytes[i];
              hash *= 1099511628211ULL;
            }
            std::cout << tp << ' ' << rank << ' ' << mtp << ' ' << name << ' '
                      << hash << '\n';
            ++count;
          }
        }
      }
    std::string ple;
    for (const auto &name : checkpoint.tensor_names())
      if (name.ends_with(".ngram_embedding.shard_0.weight")) {
        ple = name;
        break;
      }
    if (ple.empty())
      throw std::runtime_error("checkpoint lacks PLE shards");
    const auto second =
        ple.substr(0, ple.size() - std::string("0.weight").size()) + "1.weight";
    const auto first_info = checkpoint.tensor_info(ple);
    const auto boundary = first_info.shape.at(0);
    for (const auto start :
         {std::int64_t{0}, boundary - 2, boundary - 1, boundary + 1}) {
      ModelWeights weights;
      weights.name_mapper = [](std::string n) {
        return qwen3_5_parameter_name(n);
      };
      auto table = at::empty(
          {3, first_info.shape.at(1)},
          at::TensorOptions().dtype(qwen_weight_dtype(first_info.dtype)));
      qwen_register_ple_shards(weights, checkpoint, {ple, second}, table, start,
                               start + 3);
      qwen4_exp_load_weights(weights, [&](auto &&visit) {
        for (const auto &name : {second, ple})
          visit(name, [&] { return checkpoint.view(name); });
      });
      std::vector<at::Tensor> expected_rows;
      for (auto row = start; row < start + 3; ++row)
        expected_rows.push_back(
            checkpoint.view(row < boundary ? ple : second)
                .narrow(0, row < boundary ? row : row - boundary, 1));
      if (!at::equal(table.view(at::kByte),
                     at::cat(expected_rows, 0).view(at::kByte)))
        throw std::runtime_error("PLE shard-overlap mismatch");
    }
    std::cout << "PASS 4 PLE shard-overlap ranges\n";
    std::cout << "PASS " << count << " exact projection tensors\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
