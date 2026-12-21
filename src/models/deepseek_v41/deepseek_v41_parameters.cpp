#include "qvac_grid/models/deepseek_v41/deepseek_v41_local_shared.h"
#include <utility>
#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
#include <algorithm>
#include "qvac_grid/models/deepseek_v41/deepseek_v41_dspark_config.h"
#include "qvac_grid/distributed/symmetric_all_to_all.h"
#include "qvac_grid/layers/linear/mxfp8_linear.h"
#include "qvac_grid/model_executor/runtime_options.h"

namespace qvac_grid {
std::string deepseek_v41_fp8_gemm_runner_backend(const json::Value& quantization_config,
                                                 std::string_view requested,
                                                 const PackageKernels& kernels) {
  const auto backend = validate_fp8_gemm_runner_backend(requested);
  if (backend != "auto") return backend;
  const auto& quant = quantization_config.object();
  const auto string_is = [&](const char* key, std::string_view value) {
    const auto found = quant.find(key);
    return found != quant.end() && found->second.is_string() && found->second.string() == value;
  };
  const auto block = quant.find("weight_block_size");
  const bool block32 = block != quant.end() && block->second.is_array() &&
      block->second.array().size() == 2 && block->second.array()[0].integer() == 32 &&
      block->second.array()[1].integer() == 32;
  if (string_is("quant_method", "fp8") && block32 && string_is("scale_fmt", "ue8m0") &&
      package_mxfp8_dense_gemm_backend(kernels) == "flashinfer_cutedsl")
    return "flashinfer_cutedsl";
  return backend;
}

DeepseekV41Parameters::DeepseekV41Parameters(
    const json::Value& config, LinearParallelGroup tp, at::Device device,
    const PackageKernels* kernels, bool dspark, EngramConfig engram, NcclGroup* group,
    DeepseekV41AttentionParallel attention)
    : config_(dspark ? DeepseekV41DSparkConfig::from_config(config).stage_config(config)
                     : deepseek_v41_config_defaults(normalize_deepseek_v41_config(config))),
      quant_(Fp8Config::from_config(config_.at("quantization_config"))),
      attention_tp_(attention.attention_tp.value_or(tp)),
      moe_runner_backend_(attention.moe_runner_backend), moe_ep_size_(attention.moe_ep_size),
      dspark_(dspark), expert_group_(attention.expert_group),
      expert_layout_prefill_policy_(std::make_shared<ExpertLayoutPrefillPolicy>(
          attention.expert_layout_prefill_switch_rows)) {
  // Unset or auto resolves per GPU in DeepseekV2MoE (TRT-LLM on SM100/SM103).
  if (!moe_runner_backend_.empty() && moe_runner_backend_ != "auto" &&
      moe_runner_backend_ != "marlin" && moe_runner_backend_ != "humming" && moe_runner_backend_ != "humming_adaptive" &&
      moe_runner_backend_ != "humming_tp_bf16" && moe_runner_backend_ != "flashinfer_mxfp4")
    throw std::invalid_argument("V4.1 routed experts support --moe-runner-backend marlin, humming or "
                                "flashinfer_mxfp4, not " +
                                moe_runner_backend_);
  if (moe_runner_backend_ == "humming_adaptive" &&
      (moe_ep_size_ < 2 || moe_ep_size_ != tp.world_size))
    throw std::invalid_argument("adaptive Humming requires full expert parallelism within TP");
  if (kernels) {
    quant_->fp8_gemm_runner_backend = deepseek_v41_fp8_gemm_runner_backend(
        config_.at("quantization_config"), fp8_gemm_backend(), *kernels);
    // DeepseekV4ForCausalLM.autotune_prefill_kernels tunes target MXFP8
    // linears. The DSpark draft pins its fallback tactic.
    quant_->mxfp8_tuned_tactics = !dspark_;
  }
  const auto n = [&](const char* key) { return config_.at(key).integer(); };
  const auto ids = [&](const char* key) {
    std::vector<std::int64_t> result;
    for (const auto& x : config_.at(key).array()) result.push_back(x.integer());
    return result;
  };
  for (const auto* key : {"hidden_size","num_attention_heads","head_dim","o_groups","hc_mult",
                         "moe_intermediate_size","num_hidden_layers","vocab_size","q_lora_rank",
                         "o_lora_rank","n_routed_experts","n_shared_experts","index_n_heads","index_head_dim"})
    if (n(key)<=0) throw std::invalid_argument(std::string("V4.1 requires a positive ")+key);
  const auto hidden = n("hidden_size"), heads = n("num_attention_heads"),
             dim = n("head_dim"), groups = n("o_groups"), hc = n("hc_mult"),
             intermediate = n("moe_intermediate_size"), layers = n("num_hidden_layers");
  const auto& quantization = config_.at("quantization_config").object();
  const auto format = quantization.find("engram_embed_quant");
  const auto engram_format = format == quantization.end() ? "fp8" : format->second.string();
  if (engram_format != "fp8" && engram_format != "mxfp4")
    throw std::invalid_argument("unknown Engram table format " + engram_format);
  const bool packed_engram = engram_format == "mxfp4";
  if (packed_engram && ((quantization.contains("engram_embed_block_size") &&
                        quantization.at("engram_embed_block_size").integer() != 32) ||
                       (quantization.contains("engram_embed_scale_dtype") &&
                        quantization.at("engram_embed_scale_dtype").string() != "ue8m0")))
    throw std::invalid_argument("MXFP4 Engram requires UE8M0 scales in groups of 32");
  if (quantization.contains("moe_quant_algo")) {
    if (quantization.at("moe_quant_algo").string() != "NVFP4" ||
        quantization.at("group_size").integer() != 16)
      throw std::invalid_argument("mixed expert format requires group-16 NVFP4");
    mixed_quant_ = ModelOptMixedPrecisionConfig::from_config(config_.at("quantization_config"));
  }
  const auto& atp = attention_tp_;
  const bool dp_attention = attention.attention_tp.has_value();
  if (tp.world_size <= 0 || tp.rank_in_group < 0 || tp.rank_in_group >= tp.world_size ||
      intermediate % tp.world_size || atp.world_size <= 0 || atp.rank_in_group < 0 ||
      atp.rank_in_group >= atp.world_size || tp.world_size % atp.world_size ||
      tp.rank_in_group % atp.world_size != atp.rank_in_group ||
      heads % atp.world_size || groups % atp.world_size)
    throw std::invalid_argument("V4.1 parameter graph has incompatible TP partition");
  if (moe_ep_size_ <= 0 || tp.world_size % moe_ep_size_)
    throw std::invalid_argument("V4.1 --ep-size must divide the TP size");
  if (n("n_routed_experts") % moe_ep_size_)
    throw std::invalid_argument("V4.1 --ep-size must divide n_routed_experts");
  if ((dp_attention && atp.world_size == tp.world_size) ||
      (attention.enable_dp_lm_head && !dp_attention))
    throw std::invalid_argument("V4.1 attention DP requires an attention subgroup smaller than TP");
  if (!config_.at("hc_pre_from_prev_sublayer").boolean() || config_.at("q_head_norm").boolean())
    throw std::invalid_argument("V4.1 target requires hc_pre_from_prev_sublayer and q_head_norm=False");
  auto kv_sources = ids("kv_source_layer_ids"), index_sources = ids("index_source_layer_ids"),
       engram_layers = ids("engram_layer_ids"), engram_rows = ids("engram_num_embeddings"),
       ratios = ids("compress_ratios");
  if (ratios.size() < static_cast<std::size_t>(layers) || engram_layers.size() != engram_rows.size())
    throw std::invalid_argument("V4.1 layer metadata has inconsistent lengths");
  for (const auto* list : {&kv_sources,&index_sources,&engram_layers}) {
    if (!std::is_sorted(list->begin(),list->end()) ||
        std::adjacent_find(list->begin(),list->end())!=list->end() ||
        (!list->empty() && (list->front()<0 || list->back()>=layers)))
      throw std::invalid_argument("V4.1 source and Engram layers must be unique ordered target-layer ids");
  }
  for (std::int64_t i=0;i<layers;++i)
    if (ratios[i]!=0 && ratios[i]!=1 && ratios[i]!=2)
      throw std::invalid_argument("V4.1 parameter graph supports compression ratios 0, 1 and 2");
  const auto contains = [](const auto& values, auto value) {
    return std::find(values.begin(), values.end(), value) != values.end();
  };
  const auto plain = [&](const std::string& name, std::vector<std::int64_t> shape,
                         at::ScalarType dtype = at::kBFloat16) {
    auto& tensor = tensors_[name];
    tensor = at::empty(shape, at::TensorOptions().device(device).dtype(dtype));
    parameters_.add(name, tensor);
  };
  const auto projection = [&](const std::string& name, std::int64_t in,
                              std::int64_t out, char kind, bool fp8 = true,
                              const LinearParallelGroup* group = nullptr) {
    LinearOptions opts{.bias=false, .params_dtype=at::kBFloat16,
        .quant_config=fp8 ? quant_.get() : nullptr, .prefix=name,
        .device=device, .tp_group=group ? *group : tp, .kernels=kernels};
    std::unique_ptr<LinearBase> layer;
    if (kind == 'r') layer = std::make_unique<RowParallelLinear>(in,out,opts,true,false);
    else if (kind == 'c') layer = std::make_unique<ColumnParallelLinear>(in,out,opts);
    else if (kind == 'm') layer = std::make_unique<MergedColumnParallelLinear>(in,std::vector<std::int64_t>{out,out},opts);
    else layer = std::make_unique<ReplicatedLinear>(in,out,opts);
    parameters_.add(*layer,name);
    linears_.emplace(name,std::move(layer));
  };
  if(!dspark_) for (const auto* name : {"model.embed_tokens", "lm_head"}) {
    VocabParallelOptions opts{.prefix=name, .device=device, .tp_group=tp, .kernels=kernels};
    std::unique_ptr<LinearBase> layer;
    if (std::string(name) == "lm_head") {
      opts.use_attn_tp_group = attention.enable_dp_lm_head;
      opts.attn_tp_group = atp;
      layer = std::make_unique<ParallelLMHead>(n("vocab_size"),hidden,opts);
    } else {
      opts.enable_tp = !dp_attention;
      layer = std::make_unique<VocabParallelEmbedding>(n("vocab_size"),hidden,opts);
    }
    parameters_.add(*layer,name);
    linears_.emplace(name,std::move(layer));
  }
  if(!dspark_) plain("model.norm.weight",{hidden});
  else {
    const auto draft=DeepseekV41DSparkConfig::from_config(config);
    projection("model.layers.0.main_proj",hidden*draft.target_layers.size(),hidden,'p');
    plain("model.layers.0.main_norm.weight",{hidden});
    plain("model.layers."+std::to_string(layers-1)+".norm.weight",{hidden});
    plain("markov_head.markov_w1.weight",{n("vocab_size"),draft.markov_rank});
    plain("markov_head.markov_w2.weight",{n("vocab_size"),draft.markov_rank});
    plain("confidence_head.proj.weight",{1,hidden+draft.markov_rank});
  }
  DeepseekV41EngramLayout layout;
  if (!engram_layers.empty())
    layout = DeepseekV41EngramLayout::build(engram_layers.size(),n("engram_max_ngram_size"),n("engram_n_heads"),n("engram_vocab_size"));
  for (std::int64_t i=0; i<layers; ++i) {
    const auto base = "model.layers." + std::to_string(i);
    const auto attn = base + ".self_attn";
    plain(base+".input_layernorm.weight",{hidden});
    plain(base+".post_attention_layernorm.weight",{hidden});
    for (const auto* part : {"hc_attn", "hc_ffn"}) {
      plain(base+"."+part+"_fn",{(2+hc)*hc,hc*hidden},at::kFloat);
      plain(base+"."+part+"_base",{(2+hc)*hc},at::kFloat);
      plain(base+"."+part+"_scale",{3},at::kFloat);
    }
    plain(attn+".attn_sink",{heads},at::kFloat);
    if(dspark_) {
      projection(attn+".wq_a",hidden,n("q_lora_rank"),'p');
      projection(attn+".wkv",hidden,dim,'p');
    } else projection(attn+".wqkv_a",hidden,n("q_lora_rank")+dim,'p');
    projection(attn+".wq_b",n("q_lora_rank"),heads*dim,'c',true,&atp);
    projection(attn+".wo_a",heads*dim/groups,groups*n("o_lora_rank"),'c',false,&atp);
    projection(attn+".wo_b",groups*n("o_lora_rank"),hidden,'r',true,&atp);
    plain(attn+".q_norm.weight",{n("q_lora_rank")});
    plain(attn+".kv_norm.weight",{dim});
    if (contains(kv_sources,i)) {
      if (ratios[i] != 1 && ratios[i] != 2)
        throw std::invalid_argument("V4.1 KV source requires compression ratio 1 or 2");
      plain(attn+".compressor.wkv.weight",{dim,hidden});
      if (ratios[i] == 2) plain(attn+".compressor.wgate.weight",{dim,hidden});
      plain(attn+".compressor.norm.weight",{dim});
    }
    if (contains(index_sources,i)) {
      projection(attn+".indexer.wq_b",n("q_lora_rank"),n("index_n_heads")*n("index_head_dim"),'p');
      projection(attn+".indexer.weights_proj",hidden,n("index_n_heads"),'p',false);
      if (contains(kv_sources,i)) {
        plain(attn+".indexer.wk.weight",{n("index_head_dim"),dim});
        plain(attn+".indexer.k_norm.weight",{n("index_head_dim")});
      }
    }
    plain(base+".mlp.gate.weight",{n("n_routed_experts"),hidden});
    plain(base+".mlp.gate.e_score_correction_bias",{n("n_routed_experts")},at::kFloat);
    const auto* shared_group = dp_attention && deepseek_v41_local_shared(moe_runner_backend_, atp.world_size) ? &atp : nullptr;
    projection(base+".mlp.shared_experts.gate_up_proj",hidden,intermediate*n("n_shared_experts"),'m',true,shared_group);
    projection(base+".mlp.shared_experts.down_proj",intermediate*n("n_shared_experts"),hidden,'r',true,shared_group);
    const auto found = std::find(engram_layers.begin(),engram_layers.end(),i);
    if (found != engram_layers.end()) {
      const auto index = found-engram_layers.begin();
      const auto prefix = base+".engram";
      projection(prefix+".wkv",(n("engram_max_ngram_size")-1)*n("engram_n_heads")*n("engram_head_dim"),hidden*(hc+1),'p');
      plain(prefix+".q_weight",{hc,hidden});
      plain(prefix+".k_weight",{hc,hidden});
      if (device.type() == at::kMeta) {
        auto [start,end] = layout.shard_range(index,engram_rows[index],tp.rank_in_group,tp.world_size);
        plain(prefix+".embed.weight",{end-start,n("engram_head_dim")/(packed_engram ? 2 : 1)},packed_engram ? at::kByte : at::kFloat8_e4m3fn);
        plain(prefix+".embed.scale",{end-start,n("engram_head_dim")/32},at::kFloat8_e8m0fnu);
      } else {
        auto table = std::make_unique<DeepseekV41EngramTable>(layout,index,engram_rows[index],n("engram_head_dim"),tp.rank_in_group,tp.world_size,device,engram,group,packed_engram);
        table->bind(parameters_,prefix+".embed");
        tables_.push_back(std::move(table));
      }
    }
  }
  // The checkpoint-format expert weights are released when the decoder layers
  // repack them. Allocate them together so their freed pages can be unmapped.
  for (std::int64_t i = 0; i < layers; ++i) {
    const auto base = "model.layers." + std::to_string(i);
    auto experts = std::make_unique<DeepseekV41ExpertWeights>(n("n_routed_experts"),hidden,intermediate,
        tp.rank_in_group,tp.world_size,device,moe_ep_size_,nvfp4_experts(i));
    experts->bind(parameters_,base+".mlp.experts",expert_loaders_);
    experts_.push_back(std::move(experts));
  }
}

bool DeepseekV41Parameters::nvfp4_experts(std::int64_t layer) const {
  if (!mixed_quant_) return false;
  auto prefix = std::string(dspark_ ? "mtp." : "layers.") + std::to_string(layer) + ".ffn.experts";
  if (mixed_quant_->is_layer_excluded(prefix)) return false;
  auto algo = mixed_quant_->resolve_quant_algo(prefix);
  if (!algo) return false;
  if (*algo != "NVFP4") throw std::invalid_argument("unsupported expert format " + *algo + " at " + prefix);
  return true;
}

void DeepseekV41Parameters::load(TorchCheckpoint& checkpoint, DeepseekAotOps& ops) {
  if (loaded_) throw std::logic_error("V4.1 parameters have already been loaded");
  deepseek_v41_load_weights(checkpoint,parameters_,config_.at("num_hidden_layers").integer(),
                           config_.at("n_routed_experts").integer(),!dspark_,expert_loaders_,
      dspark_ ? std::function<std::string(std::string_view)>(deepseek_v41_dspark_parameter_name)
              : std::function<std::string(std::string_view)>{});
  // The parameters now own the logical expert tensors; each decoder layer's
  // Mxfp4MarlinMoEMethod processes them.
  experts_.clear();
  for (auto& table : tables_) table->embedding->finish_load();
  loaded_ = true;
}
void DeepseekV41Parameters::use_engram_symmetric_exchange(std::int64_t max_local_rows,
                                                          std::int64_t columns) {
  std::shared_ptr<SymmetricAllToAll> exchange;
  for (auto& table : tables_)
    table->embedding->use_symmetric_exchange(exchange, max_local_rows, columns);
}
std::shared_ptr<SymmetricBarrier> DeepseekV41Parameters::expert_barrier() {
  if (!expert_barrier_ && expert_group_ && symmetric_peer_copies_available(*expert_group_))
    expert_barrier_ = std::make_shared<SymmetricBarrier>(*expert_group_);
  return expert_barrier_;
}
EngramEmbedding& DeepseekV41Parameters::engram(const std::string& name) const {
  for (const auto& table : tables_) if (table->weight.data_ptr() == tensor(name+".weight").data_ptr()) return *table->embedding;
  throw std::out_of_range("Engram embedding not found: "+name);
}
LinearBase& DeepseekV41Parameters::linear(const std::string& name) const {
  return *linears_.at(name);
}
at::Tensor DeepseekV41Parameters::take(const std::string& name) {
  auto& data=parameters_.parameters.at(name)->data;
  if (!data.defined()) throw std::logic_error("V4.1 parameter was already consumed: "+name);
  return std::exchange(data,at::Tensor());
}
void DeepseekV41Parameters::replace(const std::string& name, at::Tensor processed) {
  auto& data=parameters_.parameters.at(name)->data;
  if (data.defined() || !processed.defined())
    throw std::logic_error("V4.1 parameter replacement requires a consumed parameter: "+name);
  data=std::move(processed);
}
const at::Tensor& DeepseekV41Parameters::tensor(const std::string& name) const {
  return parameters_.parameters.at(name)->data;
}
}  // namespace qvac_grid
