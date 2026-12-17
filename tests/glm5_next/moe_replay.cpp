#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/models/glm5_next/glm5_next_moe.h"
#include "qvac_grid/models/glm5_next/glm5_next_decoder_layer.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAGraph.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
using namespace qvac_grid;
namespace {
void same(const at::Tensor& x, const at::Tensor& y, const std::string& what) {
  if (x.scalar_type() != y.scalar_type() || x.sizes() != y.sizes() ||
      !at::equal(x.contiguous().view(at::kByte), y.contiguous().view(at::kByte)))
    throw std::runtime_error("bit-exact mismatch: " + what);
}
double distance(const at::Tensor& x, const at::Tensor& y) {
  if (!x.isfinite().all().item<bool>() || !y.isfinite().all().item<bool>())
    throw std::runtime_error("nonfinite layer differential");
  return (x.to(at::kFloat)-y.to(at::kFloat)).abs().max().item<double>();
}
double reference_spread(const std::vector<at::Tensor>& refs, size_t begin = 0) {
  auto lower = refs.at(begin).to(at::kFloat).clone();
  auto upper = lower.clone();
  for (size_t i = begin; i < refs.size(); ++i) {
    const auto value = refs[i].to(at::kFloat);
    if (refs[i].sizes() != refs[begin].sizes() ||
        refs[i].scalar_type() != refs[begin].scalar_type() ||
        !value.isfinite().all().item<bool>())
      throw std::runtime_error("invalid upstream reference tensor");
    at::minimum_out(lower, lower, value);
    at::maximum_out(upper, upper, value);
  }
  // max_{a,b} ||a-b||_inf = ||coordinate_max - coordinate_min||_inf.
  // This preserves the pairwise criterion with linear reference-set cost.
  return distance(lower, upper);
}
// The reference SM90 Marlin MoE reduces split-K partials with atomics, so its
// references are a sample of its own run-to-run variation, and native is
// accepted inside that sample's spread. Each launch contributes raw outputs
// and the coordinate-wise envelope (.lower/.upper) of all its calls; the
// spread and distances depend only on coordinate minima and maxima, so the
// envelope stands for every recorded call. The sample must cover the variation:
// each launch is checked against the other launches' spread by the criterion
// native is held to (leave-one-out). Atomic orderings have a long tail, so a
// finite sample leaves a few launches outside the others; at least
// kMinLeaveOneOutCoverage of these checks must pass, or the fixture needs
// more independent launches.
constexpr double kMinLeaveOneOutCoverage = 0.99;
int undersampled_launches(const std::vector<at::Tensor>& refs, size_t per_launch,
                          const std::string& key, int rank, int& checks) {
  const size_t launches = refs.size() / per_launch;
  if (launches < 2 || launches * per_launch != refs.size())
    throw std::runtime_error("invalid upstream launch grouping: " + key);
  checks += static_cast<int>(launches);
  std::vector<at::Tensor> lower, upper;
  for (size_t l = 0; l < launches; ++l) {
    const std::vector<at::Tensor> group(refs.begin() + l * per_launch, refs.begin() + (l + 1) * per_launch);
    lower.push_back(group.front().to(at::kFloat).clone());
    upper.push_back(lower.back().clone());
    for (const auto& ref : group) {
      at::minimum_out(lower.back(), lower.back(), ref.to(at::kFloat));
      at::maximum_out(upper.back(), upper.back(), ref.to(at::kFloat));
    }
  }
  int failures = 0;
  for (size_t held = 0; held < launches; ++held) {
    at::Tensor others_lower, others_upper;
    for (size_t l = 0; l < launches; ++l) {
      if (l == held) continue;
      if (!others_lower.defined()) {
        others_lower = lower[l].clone(); others_upper = upper[l].clone(); continue;
      }
      at::minimum_out(others_lower, others_lower, lower[l]);
      at::maximum_out(others_upper, others_upper, upper[l]);
    }
    const double spread = distance(others_lower, others_upper);
    // max over the other references of ||ref - other||_inf: some reference
    // attains each bound at every coordinate, so the farther bound decides it.
    double worst = 0;
    for (size_t i = held * per_launch; i < (held + 1) * per_launch; ++i)
      worst = std::max({worst, distance(refs[i], others_lower), distance(refs[i], others_upper)});
    if (worst > spread) {
      ++failures;
      std::cout << "UNDERSAMPLED rank=" << rank << " key=" << key << " launch=" << held
                << " others_spread=" << spread << " launch_distance=" << worst << '\n';
    }
  }
  return failures;
}
// Separate diagnostic mode: never contributes references or changes acceptance.
// Atomic and FP32-reduction traces isolate repacking, activation and reduction
// from the reference split-K ordering. Raw tensors stay in the supplied
// directory.
void diagnose(Glm5NextMoE& moe, TorchCheckpoint& fixture, PackageKernels& kernels,
              const at::Device& device, const std::filesystem::path& directory,
              int rank, const std::string& selected_input = "") {
  std::filesystem::create_directories(directory);
  std::ofstream metadata(directory / ("rank" + std::to_string(rank) + ".jsonl"));
  std::vector<std::pair<std::string, at::Tensor>> pending;
  const auto dump = [&](const std::string& name, const at::Tensor& value, bool hash_only = false) {
    auto host = value.detach().contiguous().to(at::kCPU);
    std::string_view bytes(static_cast<const char*>(host.const_data_ptr()), host.nbytes());
    const auto file = "rank" + std::to_string(rank) + "." + name + ".bin";
    metadata << "{\"name\":" << json::quote_string(name)
             << ",\"dtype\":" << json::quote_string(c10::toString(host.scalar_type()))
             << ",\"shape\":[";
    for (int d = 0; d < host.dim(); ++d) metadata << (d ? "," : "") << host.size(d);
    metadata << "],\"sha256\":" << json::quote_string(sha256_hex(bytes))
             << ",\"file\":" << (hash_only ? "null" : json::quote_string(file)) << "}\n";
    if (!hash_only) std::ofstream(directory / file, std::ios::binary).write(bytes.data(), bytes.size());
  };
  auto& layer = moe.experts();
  MarlinMoeQuantInfo quant;
  quant.w13_qweight = layer.w13_weight; quant.w2_qweight = layer.w2_weight;
  quant.w13_scales = layer.w13_weight_scale; quant.w2_scales = layer.w2_weight_scale;
  quant.w13_global_scale = layer.w13_weight_scale_2; quant.w2_global_scale = layer.w2_weight_scale_2;
  for (const auto& [name, tensor] : std::vector<std::pair<std::string, at::Tensor>>{
      {"w13_weight", quant.w13_qweight}, {"w2_weight", quant.w2_qweight},
      {"w13_weight_scale", quant.w13_scales}, {"w2_weight_scale", quant.w2_scales},
      {"w13_weight_scale_2", quant.w13_global_scale}, {"w2_weight_scale_2", quant.w2_global_scale}})
    dump(name, tensor, true);
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.index()));
  for (const auto& label : {std::string("batch"), std::string("decoder")}) {
    for (int batch : {1, 8, 16, 17}) {
      const auto key = label + std::to_string(batch) + ".";
      if (!selected_input.empty() && selected_input != key) continue;
      auto x = fixture.load(key + "input", device);
      auto route = moe.route(x);
      for (int repeat = 0; repeat < (selected_input.empty() ? 1 : 64); ++repeat) {
      for (bool atomic : {true, false}) {
        const auto tag = key + (selected_input.empty() ? "" : "repeat" + std::to_string(repeat) + ".") +
            (atomic ? "atomic." : "fp32.");
        auto ops = make_marlin_moe_kernels(kernels);
        const auto gemm = ops.marlin_moe_gemm;
        ops.marlin_moe_gemm = [&](const MarlinMoeGemmCall& call) {
          gemm(call);
          const auto stage = tag + (call.mul_topk_weights ? "down." : "gate_up.");
          // Keep tracing on the device until all forwards finish. A host copy
          // here synchronizes each GEMM and changes atomic split-K timing.
          // Gate-up aliases the down cache, so preserve it before reuse.
          pending.emplace_back(stage + "input", call.a);
          pending.emplace_back(stage + "output",
                               call.mul_topk_weights ? call.c : call.c.clone());
          pending.emplace_back(stage + "sorted", call.sorted_token_ids);
          pending.emplace_back(stage + "experts", call.expert_ids);
          pending.emplace_back(stage + "count", call.num_tokens_post_padded);
        };
        quant.use_atomic_add = atomic;
        const auto trace = fused_marlin_moe(x, route, quant, layer.config(), ops, sms);
        pending.emplace_back(tag + "output", trace.output);
      }
      }
    }
  }
  for (const auto& [name, tensor] : pending) dump(name, tensor);
  std::cout << "DIAGNOSTIC_ONLY rank=" << rank << " (no acceptance result)\n";
}
}
int main(int argc, char** argv) {
  try {
    const bool diagnostic = (argc == 7 || argc == 9) && std::string(argv[5]) == "--diagnose";
    const bool supplementary = (argc == 7 || argc == 9) && std::string(argv[5]) == "--supplementary";
    const bool filtered = argc == 9 && (supplementary || diagnostic) && std::string(argv[7]) == "--case";
    const std::string selected_case = filtered ? argv[8] : "";
    if (argc == 9 && !filtered) throw std::invalid_argument("expected --case RANK:INPUT");
    if (filtered && diagnostic) {
      const auto colon = selected_case.find(':');
      const auto key = colon == std::string::npos ? "" : selected_case.substr(colon+1);
      if (colon != 1 || selected_case[0] < '0' || selected_case[0] > '3' ||
          (key != "batch1." && key != "batch8." && key != "batch16." && key != "batch17." &&
           key != "decoder1." && key != "decoder8." && key != "decoder16." && key != "decoder17."))
        throw std::invalid_argument("unknown diagnostic RANK:INPUT");
    }
    if (argc != 5 && !diagnostic && !supplementary)
      throw std::invalid_argument("usage: moe_replay MANIFEST MODEL FIXTURE_DIR DEVICE [--diagnose OUTPUT_DIR | --supplementary REFERENCE_DIR] [--case RANK:INPUT]");
    const int index = std::stoi(argv[4]);
    c10::cuda::CUDAGuard guard(index);
    const auto stream = c10::cuda::getStreamFromPool();
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    const at::Device device(at::kCUDA, index);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, index);
    auto config = Glm5NextConfig::from_model_directory(argv[2]);
    auto quant = get_quant_config(argv[2], glm5_next_packed_modules_mapping(),
                                  &glm5_next_hf_to_native_mapper());
    auto* fp4 = dynamic_cast<ModelOptFp4Config*>(quant.get());
    if (!fp4) throw std::runtime_error("fixture requires ModelOpt FP4 metadata");
    TorchCheckpoint checkpoint(argv[2]);
    const auto layer_id = config.integer("first_k_dense_replace");
    const auto prefix = "model.layers."+std::to_string(layer_id)+".mlp";
    auto excluded_text = config.text_config().object();
    excluded_text["quantization_config"] = json::parse(
        "{\"quant_algo\":\"NVFP4\",\"group_size\":16,\"exclude_modules\":[" +
        json::quote_string(prefix+".shared_experts") + "]}");
    auto excluded_shared = Glm5NextConfig::from_json(
        "{\"text_config\":" + http_json::serialize_json(json::Value(std::move(excluded_text))) + "}");
    bool rejected = false;
    try {
      ModelWeights invalid_weights;
      auto excluded_quant = ModelOptFp4Config::from_config(excluded_shared.quantization_config());
      Glm5NextMoE invalid(invalid_weights,excluded_shared,excluded_quant.get(),
          excluded_shared.integer("n_shared_experts"),prefix,layer_id,kernels,device,0,4);
    } catch (const std::invalid_argument& e) {
      rejected = std::string(e.what()).find("separate shared-expert path") != std::string::npos;
    }
    if (!rejected) throw std::runtime_error("excluded shared experts entered fused NVFP4 storage");
    const auto sample_directory = supplementary ? std::filesystem::path(argv[6]) /
        ("candidate-samples-" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()))
        : std::filesystem::path{};
    int cases = 0, exact_failures = 0, spread_failures = 0, undersampled = 0, launch_checks = 0;
    for (int rank = 0; rank < 4; ++rank) {
      if (filtered && !selected_case.starts_with(std::to_string(rank) + ":")) continue;
      TorchCheckpoint fixture(std::filesystem::path(argv[3])/ ("rank"+std::to_string(rank)));
      const auto get = [&](const std::string& key) { return fixture.load(key, device); };
      std::unique_ptr<TorchCheckpoint> extra;
      if (supplementary)
        extra = std::make_unique<TorchCheckpoint>(std::filesystem::path(argv[6]) /
            ("rank" + std::to_string(rank)));
      const auto selected = [&](const std::string& key) {
        return (!filtered || selected_case == std::to_string(rank) + ":" + key) &&
            (!extra || extra->contains(key + "output.launch0.eager0"));
      };
      // The fixed supplementary protocol supplies twenty independent processes,
      // each with five eager and five graph recordings. Preserve every original
      // reference too; only the six unresolved inputs are replayed in this mode.
      double supplementary_spread = 0;
      size_t supplementary_begin = 0;
      const auto append_extra = [&](std::vector<at::Tensor>& refs, const std::string& key) {
        if (!extra) return;
        supplementary_begin = refs.size();
        for (int launch = 0; launch < 20; ++launch)
          for (const auto& mode : {std::string("eager"), std::string("graph")})
            for (int repeat = 0; repeat < 5; ++repeat)
              refs.push_back(extra->load(key + ".launch" + std::to_string(launch) +
                  "." + mode + std::to_string(repeat), device));
        auto names = extra->tensor_names();
        std::sort(names.begin(), names.end());
        for (const auto& name : names)
          if (name.starts_with(key + ".additional."))
            refs.push_back(extra->load(name, device));
        supplementary_spread = reference_spread(refs, supplementary_begin);
      };
      // The controller verifies these twenty processes ran on the replay host.
      // Also require their own bound, so retained cross-host references cannot
      // enlarge the same-host allowance when moving an unresolved-case replay.
      const auto check_supplementary = [&](const at::Tensor& output,
                                            const std::vector<at::Tensor>& refs,
                                            const std::string& key,
                                            const at::Tensor& branch = at::Tensor{}) {
        if (!extra) return;
        // Preserve every candidate sample, including failures, for coordinate-
        // level diagnosis. These files are never loaded as reference tensors.
        static int sample = 0;
        const auto& directory = sample_directory;
        std::filesystem::create_directories(directory);
        const auto name = "rank" + std::to_string(rank) + "." + key + "." +
            std::to_string(sample++);
        for (const auto& [suffix, tensor] : std::vector<std::pair<std::string, at::Tensor>>{
                 {"", output}, {".ffn", branch}}) {
          if (!tensor.defined()) continue;
          const auto host = tensor.detach().contiguous().to(at::kCPU);
          const std::string_view bytes(static_cast<const char*>(host.const_data_ptr()), host.nbytes());
          std::ofstream(directory / (name + suffix + ".bin"), std::ios::binary)
              .write(bytes.data(), bytes.size());
          std::ofstream metadata(directory / (name + suffix + ".json"));
          metadata << "{\"dtype\":" << json::quote_string(c10::toString(host.scalar_type()))
                   << ",\"shape\":[";
          for (int d = 0; d < host.dim(); ++d)
            metadata << (d ? "," : "") << host.size(d);
          metadata << "],\"sha256\":" << json::quote_string(sha256_hex(bytes)) << "}\n";
        }
        double worst = 0;
        for (size_t i = supplementary_begin; i < refs.size(); ++i)
          worst = std::max(worst, distance(output, refs[i]));
        if (worst > supplementary_spread) ++spread_failures;
        std::cout << "rank=" << rank << " supplementary=" << key
                  << " upstream_spread=" << supplementary_spread
                  << " native_distance=" << worst << '\n';
      };
      // FIXTURE_DIR holds the first collector launch; launch1, launch2, ... hold
      // further independent launches. Every one present is used.
      std::vector<std::unique_ptr<TorchCheckpoint>> launches;
      for (int n = 1;; ++n) {
        auto path = std::filesystem::path(argv[3])/ ("launch"+std::to_string(n));
        if (!std::filesystem::exists(path/"identity.json")) break;
        launches.push_back(std::make_unique<TorchCheckpoint>(path/("rank"+std::to_string(rank))));
      }
      if (launches.size() < 9)
        throw std::runtime_error("MoE replay requires at least ten independent upstream collector launches");
      ModelWeights weights;
      Glm5NextMoE moe(weights, config, fp4, config.integer("n_shared_experts"), prefix, layer_id, kernels, device, rank, 4);
      glm5_next_load_checkpoint(weights, checkpoint, config.integer("num_hidden_layers"), true,
          config.integer("n_routed_experts"), config.integer("n_shared_experts"));
      if (diagnostic) {
        diagnose(moe, fixture, kernels, device, argv[6], rank,
            filtered ? selected_case.substr(selected_case.find(':')+1) : "");
        continue;
      }
      for (int batch : {1, 2, 4, 8, 16, 17, 64, 128, 512}) {
        const auto key = "batch"+std::to_string(batch)+".";
        if (!selected(key)) continue;
        auto x = get(key+"input");
        auto route = moe.route(x);
        same(route.router_logits, get(key+"logits"), key+"logits");
        same(route.topk_ids, get(key+"ids"), key+"ids");
        same(route.topk_weights, get(key+"weights"), key+"weights");
        std::vector<at::Tensor> refs;
        for (int r=0; r<5; ++r) refs.push_back(get(key+"output"+std::to_string(r)));
        for (const auto* bound : {".lower", ".upper"}) refs.push_back(get(key+"output"+bound));
        for (const auto& launch : launches) {
          same(x,launch->load(key+"input",device),key+"launch input");
          same(route.router_logits,launch->load(key+"logits",device),key+"launch logits");
          same(route.topk_ids,launch->load(key+"ids",device),key+"launch ids");
          same(route.topk_weights,launch->load(key+"weights",device),key+"launch weights");
          for (int r=0; r<5; ++r) refs.push_back(launch->load(key+"output"+std::to_string(r),device));
          for (const auto* bound : {".lower", ".upper"}) refs.push_back(launch->load(key+"output"+bound,device));
        }
        undersampled += undersampled_launches(refs, 7, key + "output", rank, launch_checks);
        append_extra(refs, key + "output");
        const double spread = reference_spread(refs);
        for (int r=0; r<3; ++r) {
          auto y = moe.experts().forward(x, route);
          check_supplementary(y, refs, key + "eager");
          double worst = 0;
          for (const auto& ref : refs) worst = std::max(worst, distance(y, ref));
          std::cout << "rank=" << rank << " batch=" << batch << " repeat=" << r
                    << " upstream_spread=" << spread << " native_distance=" << worst << '\n';
          if (worst > spread) ++spread_failures;
        }
        stream.synchronize();
        at::cuda::CUDAGraph graph;
        graph.capture_begin();
        auto graph_route = moe.route(x);
        auto graph_output = moe.experts().forward(x,graph_route);
        graph.capture_end();
        for (int replay=0; replay<3; ++replay) {
          graph.replay();
          same(graph_route.router_logits,get(key+"logits"),key+"graph logits");
          same(graph_route.topk_ids,get(key+"ids"),key+"graph ids");
          same(graph_route.topk_weights,get(key+"weights"),key+"graph weights");
          check_supplementary(graph_output, refs, key + "graph");
          double worst = 0;
          for (const auto& ref : refs) worst = std::max(worst,distance(graph_output,ref));
          if (worst > spread) ++spread_failures;
          std::cout << "rank=" << rank << " batch=" << batch << " graph=" << replay
                    << " upstream_spread=" << spread << " native_distance=" << worst << '\n';
        }
        if (batch > 1) {
          auto padded = moe.route(x, batch-1);
          same(padded.topk_ids.slice(0, 0, batch-1), route.topk_ids.slice(0, 0, batch-1), "padded live ids");
          if (!padded.topk_ids[batch-1].eq(-1).all().item<bool>()) throw std::runtime_error("padding ids");
        }
        ++cases;
      }
      auto empty = at::empty({0,config.integer("hidden_size")},at::TensorOptions().device(device).dtype(at::kBFloat16));
      same(moe.forward(empty),empty,"empty rank");

      // Actual checkpoint mHC reads, the 16/17 fusion transition, and the
      // routed FFN composed with residual writes. Attention is injected from
      // its frozen output, so this test owns no DSA/KDA implementation.
      ModelWeights decoder_weights;
      const auto identity=[](const at::Tensor& t){return t;};
      Glm5NextDecoderLayer decoder(decoder_weights,config,fp4,config.integer("n_shared_experts"),
          "model.layers."+std::to_string(layer_id),layer_id,kernels,device,rank,4,
          identity);
      glm5_next_load_checkpoint(decoder_weights,checkpoint,config.integer("num_hidden_layers"),true,
          config.integer("n_routed_experts"),config.integer("n_shared_experts"));
      for (int batch : {1,8,16,17,128}) {
        const auto key="decoder"+std::to_string(batch)+".";
        if (!selected(key)) continue;
        const auto load=[&](const std::string& name){return get(key+name);};
        auto streams=load("streams");
        auto attn=decoder.read_attention(streams);
        same(attn.layer_input,load("attention_input"),key+"attention read");
        same(attn.post,load("attention_post"),key+"attention post");
        same(attn.combine.flatten(1),load("attention_combine"),key+"attention combine");
        auto ffn=decoder.read_ffn(load("attention_output"),streams,attn);
        same(ffn.residual,load("ffn_residual"),key+"residual");
        same(ffn.pre.layer_input,load("input"),key+"FFN read");
        same(ffn.pre.post,load("ffn_post"),key+"FFN post");
        same(ffn.pre.combine,load("ffn_combine"),key+"FFN combine");
        std::vector<at::Tensor> refs;
        for(int r=0;r<5;++r) {
          refs.push_back(load("streams_output"+std::to_string(r)));
          same(decoder.finish_ffn(load("output"+std::to_string(r)),ffn),refs.back(),
              key+"deterministic residual write");
        }
        for (const auto* bound : {".lower", ".upper"}) refs.push_back(load(std::string("streams_output")+bound));
        for (const auto& launch:launches) {
          for (const auto& name : {"streams", "attention_output", "attention_input",
              "attention_post", "attention_combine", "ffn_residual", "input", "ffn_post", "ffn_combine"})
            same(load(name),launch->load(key+name,device),key+"launch "+name);
          for(int r=0;r<5;++r) {
            refs.push_back(launch->load(key+"streams_output"+std::to_string(r),device));
            same(decoder.finish_ffn(launch->load(key+"output"+std::to_string(r),device),ffn),
                refs.back(),key+"launch deterministic residual write");
          }
          for (const auto* bound : {".lower", ".upper"})
            refs.push_back(launch->load(key+"streams_output"+bound,device));
        }
        undersampled += undersampled_launches(refs, 7, key + "streams_output", rank, launch_checks);
        append_extra(refs, key + "streams_output");
        const double spread = reference_spread(refs);
        for(int r=0;r<3;++r) {
          auto branch=decoder.feed_forward(ffn.pre.layer_input);
          auto output=decoder.finish_ffn(branch,ffn);
          check_supplementary(output, refs, key + "eager", branch);
          double worst=0;
          for(const auto& ref:refs) worst=std::max(worst,distance(output,ref));
          if(worst>spread) ++spread_failures;
          std::cout << "rank=" << rank << " decoder=" << batch << " repeat=" << r
                    << " upstream_spread=" << spread << " native_distance=" << worst << '\n';
        }
        auto attention_output=load("attention_output");
        stream.synchronize();
        at::cuda::CUDAGraph graph;
        graph.capture_begin();
        auto graph_attn=decoder.read_attention(streams);
        auto graph_ffn=decoder.read_ffn(attention_output,streams,graph_attn);
        auto graph_branch=decoder.feed_forward(graph_ffn.pre.layer_input);
        auto graph_output=decoder.finish_ffn(graph_branch,graph_ffn);
        graph.capture_end();
        for(int r=0;r<3;++r) {
          graph.replay();
          same(graph_attn.layer_input,load("attention_input"),key+"graph attention read");
          same(graph_attn.post,load("attention_post"),key+"graph attention post");
          same(graph_attn.combine.flatten(1),load("attention_combine"),key+"graph attention combine");
          same(graph_ffn.residual,load("ffn_residual"),key+"graph residual");
          same(graph_ffn.pre.layer_input,load("input"),key+"graph FFN read");
          same(graph_ffn.pre.post,load("ffn_post"),key+"graph FFN post");
          same(graph_ffn.pre.combine,load("ffn_combine"),key+"graph FFN combine");
          check_supplementary(graph_output, refs, key + "graph", graph_branch);
          double worst=0;
          for(const auto& ref:refs) worst=std::max(worst,distance(graph_output,ref));
          if(worst>spread) ++spread_failures;
          std::cout << "rank=" << rank << " decoder=" << batch << " graph=" << r
                    << " upstream_spread=" << spread << " native_distance=" << worst << '\n';
        }
        ++cases;
      }
      // Dense and separate shared paths use the SAME shared linear methods;
      // the default MoE above has no separate shared output or reduction.
      // The reference SM90 shared-expert split-K uses atomic adds. Compare that
      // path to its own independent-launch spread; dense stays bit-exact.
      const auto check_linear = [&](const at::Tensor& output, const std::string& key) {
        // Shared references are each launch's first call and the envelope of all its calls.
        const bool atomic = key.starts_with("shared");
        std::vector<at::Tensor> refs{get(key)};
        if (atomic) for (const auto* bound : {".lower", ".upper"}) refs.push_back(get(key+bound));
        for (const auto& launch : launches) {
          refs.push_back(launch->load(key,device));
          if (atomic) for (const auto* bound : {".lower", ".upper"}) refs.push_back(launch->load(key+bound,device));
        }
        if (atomic) undersampled += undersampled_launches(refs, 3, key, rank, launch_checks);
        append_extra(refs, key);
        check_supplementary(output, refs, key);
        const double spread = reference_spread(refs);
        double worst = 0;
        for (size_t a=0; a<refs.size(); ++a) {
          worst = std::max(worst,distance(output,refs[a]));
          if (output.scalar_type() != refs[a].scalar_type() || output.sizes() != refs[a].sizes())
            throw std::runtime_error("linear differential metadata mismatch: " + key);
          if (key.starts_with("dense") &&
              !at::equal(output.contiguous().view(at::kByte),refs[a].contiguous().view(at::kByte)))
            ++exact_failures;
        }
        if (atomic) {
          if (worst > spread) ++spread_failures;
          if (spread == 0) for (const auto& ref : refs) same(output,ref,key);
        }
        std::cout << "rank=" << rank << " linear=" << key << " upstream_spread=" << spread
                  << " native_distance=" << worst << " exact_failures=" << exact_failures << std::endl;
      };
      for (const auto& label : {std::string("dense"), std::string("shared")}) {
        if (extra && label == "dense") continue;
        ModelWeights dense_weights;
        ModelOptFp4Config quant(true, {}, 16, {}, {});
        quant.set_linear_backend("marlin");
        AutotuneTable tuning(json::parse("{}"));
        const auto dense_prefix = label == "dense" ? "model.layers.0.mlp" : prefix+".shared_experts";
        DenseGatedMlp mlp(dense_weights, &quant, dense_prefix, config.integer("hidden_size"),
            config.integer(label == "dense" ? "intermediate_size" : "moe_intermediate_size"),
            true, kernels, tuning, device, rank, 4, config.text_config().object().at("swiglu_limit").number());
        glm5_next_load_checkpoint(dense_weights, checkpoint, config.integer("num_hidden_layers"));
        if (mlp.fused_silu_fp4()) throw std::runtime_error("Marlin entered W4A4 activation quantization");
        for (int batch : {1, 17, 128}) {
          const auto key = label+std::to_string(batch)+".";
          if (!selected(key)) continue;
          auto x = get(key+"input");
          auto gu = mlp.gate_up(x);
          check_linear(gu,key+"gate_up");
          auto output = mlp.down(gu);
          check_linear(output,key+"output");
          for (const auto& launch:launches) {
            same(x,launch->load(key+"input",device),key+"launch input");
          }
          ++cases;
        }
      }
    }
    if (diagnostic) return 0;
    if (supplementary && cases != (filtered ? 1 : 6))
      throw std::runtime_error("supplementary replay did not execute every selected rank/input case");
    if (filtered) std::cout << "SELECTED_CASE_ONLY " << selected_case << " (does not qualify the full suite)\n";
    const double coverage =
        launch_checks ? 1.0 - static_cast<double>(undersampled) / launch_checks : 1.0;
    std::cout << "Completed " << cases << " TP4 rank/layer cases; linear exact failures="
              << exact_failures << "; routed/composition spread failures=" << spread_failures
              << "; undersampled upstream launches=" << undersampled << "/" << launch_checks
              << " (leave-one-out coverage " << coverage << ")" << std::endl;
    if (coverage < kMinLeaveOneOutCoverage)
      throw std::runtime_error("upstream references undersample upstream's own run-to-run variation: "
                               "record more independent collector launches (launchN)");
    if (exact_failures || spread_failures)
      throw std::runtime_error("dense exact or shared/routed/composition spread acceptance failed");
    std::cout << "PASS exact router/dense/mHC, measured shared/routed/composition spread\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
