#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/model_executor/cuda_graph_pool_lease.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) return 77;
  const bool graphs=argc==5 && std::string_view(argv[4])=="graphs";
  if(argc==5 && !graphs)throw std::invalid_argument("unknown attention replay mode");
  try {
    const std::filesystem::path root(argv[1]);
    std::ifstream file(root / "config.json");
    std::ostringstream text;
    text << file.rdbuf();
    const auto config = json::parse(text.str());
    const auto n = [&](const char* key) { return config.at(key).integer(); };
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(argv[2]), argv[3]);
    PackageKernels kernels(package, 0);
    DeepseekAotOps ops(*package, 0);
    FlashMlaAot flash(*package, 0);
    const at::Device device(at::kCUDA, 0);
    DeepseekV41Parameters params(config, {0, n("replay_tp")}, device, &kernels);
    // Load the production attention parameters through their production loaders.
    // Unexecuted FFN/Engram slots are minimized only in this standalone fixture.
    ModelWeights attention;
    for (std::int64_t layer = 0; layer < n("num_hidden_layers"); ++layer) {
      const auto base = "model.layers." + std::to_string(layer) + ".self_attn";
      for (const auto* suffix : {".wqkv_a", ".wq_b", ".wo_a", ".wo_b"})
        attention.add(params.linear(base + suffix), base + suffix);
      if (params.bindings().parameters.contains(base + ".indexer.wq_b.weight"))
        for (const auto* suffix : {".indexer.wq_b", ".indexer.weights_proj"})
          attention.add(params.linear(base + suffix), base + suffix);
    }
    for (const auto& [name, parameter] : params.bindings().parameters)
      if (name.find(".self_attn.") != std::string::npos &&
          !attention.parameters.contains(name))
        attention.add(name, *parameter);
    TorchCheckpoint checkpoint(root / "checkpoint");
    deepseek_v41_load_weights(checkpoint, attention, n("num_hidden_layers"),
                             n("n_routed_experts"), true);
    TorchCheckpoint fixture(root);
    const auto get = [&](const std::string& key) { return fixture.view(key).to(device); };
    std::ifstream cases_file(root / "cases.txt");
    std::vector<std::int64_t> calls;
    std::int64_t call;
    while (cases_file >> call) calls.push_back(call);
    if (calls.empty() || calls.front() != 0)
      throw std::runtime_error("attention replay requires prefill then decode captures");
    const auto prompt = fixture.view("0.0.input").size(0);
    const auto context = std::max(prompt + calls.back(),
        config.object().contains("replay_graph_context")?n("replay_graph_context"):std::int64_t{0});
    DeepseekV41PoolOptions options;
    for (const auto& value : config.at("compress_ratios").array())
      if (options.compress_ratios.size() < static_cast<std::size_t>(n("num_hidden_layers")))
        options.compress_ratios.push_back(value.integer());
    for (const auto& value : config.at("kv_source_layer_ids").array())
      options.kv_source_layer_ids.push_back(value.integer());
    options.page_size = DeepseekV4CacheLayout::packaged_defaults().page_size;
    options.head_dim = n("head_dim"); options.rope_dim = n("qk_rope_head_dim");
    options.index_head_dim = n("index_head_dim");
    options.window = n("sliding_window");
    const auto page = options.page_size;
    const auto capacity = (context + page - 1) / page * page;
    DeepseekV41PoolSizes sizes;
    sizes.full_tokens = sizes.swa_tokens = capacity;
    sizes.max_running_requests = 1;
    sizes.c2_state_rows = ((sizes.max_running_requests + 1) * 2 + 4) / 2 * 2;
    DeepseekV41KvPool pool(options, sizes, device);
    DeepseekV4AttnBackend backend(params, config, kernels, ops, flash, pool,
        {0, n("replay_tp")}, page, get("freqs_uncompressed"), get("freqs_compressed"));
    ForwardContextScope forward_scope({backend});ForwardBatch batch;
    const auto longs = at::TensorOptions().device(device).dtype(at::kLong);
    auto table = at::zeros({2, context}, longs.dtype(at::kInt));
    table[1].copy_(at::arange(page, page + context, longs));
    auto mapping = at::arange(capacity + page, longs);
    auto requests = at::ones({1}, longs);
    auto graph_pos=at::zeros({1},longs),graph_req=at::zeros({1},longs),graph_loc=at::zeros({1},longs);
    std::vector<at::Tensor> graph_inputs;
    if(graphs && calls.size()<2)throw std::invalid_argument("graph replay requires decode captures");
    if(graphs)for(std::int64_t layer=0;layer<n("num_hidden_layers");++layer)
      graph_inputs.push_back(at::zeros_like(get("1."+std::to_string(layer)+".input")));
    auto graph_prepared=std::make_shared<DSV4LowRatioMetadata>(backend.prepare(graph_pos,graph_req,graph_loc,table,mapping,{1},{1},true));
    auto& graph_metadata=*graph_prepared;
    graph_metadata.max_sequence_length=context;
    const auto graph_forward=[&]() {
      backend.forward_metadata=graph_prepared;batch.forward_mode=ForwardMode::DECODE;
      std::vector<at::Tensor> output;
      for(std::int64_t layer=0;layer<n("num_hidden_layers");++layer)
        output.push_back(backend.forward_low_ratio_layer(layer,graph_inputs[layer],batch));
      return at::cat(output,1);
    };
    const auto graph_pool=at::cuda::graph_pool_handle();
    CudaGraphPoolLease lease({0},graph_pool);
    MultiDeviceCudaGraph graph({0},graph_pool);
    std::int64_t checks = 0;
    for (const auto step : calls) {
      const auto length = prompt + step;
      const auto rows = step == 0 ? prompt : 1;
      auto positions = at::arange(length - rows, length, longs);
      auto prepared = std::make_shared<DSV4LowRatioMetadata>(backend.prepare(positions, requests, positions + page,
          table, mapping, {length}, {rows}, step != 0));
      auto& metadata=*prepared;backend.forward_metadata=prepared;
      batch.forward_mode=step?ForwardMode::DECODE:ForwardMode::EXTEND;
      if(graphs && step) {
        if(!graph.captured()) {
          graph.activate_streams();
          for(int warmup=0;warmup<2;++warmup) {
            (void)graph_forward();c10::cuda::device_synchronize();
            graph_metadata.schedules={};
          }
          graph.capture(graph_forward);
        }
        graph.activate_streams();
        graph_pos.copy_(positions);graph_req.copy_(requests);graph_loc.copy_(positions+page);
        auto live=backend.prepare(graph_pos,graph_req,graph_loc,table,mapping,{length},{1},true);
        live.max_sequence_length=context;
        DeepseekV4AttnBackend::refresh_decode_graph_metadata(graph_metadata,live);
        for(std::int64_t layer=0;layer<n("num_hidden_layers");++layer)
          graph_inputs[layer].copy_(get(std::to_string(step)+"."+std::to_string(layer)+".input"));
        graph.replay();
        auto outputs=graph.output().cpu();
        const auto width=outputs.size(1)/n("num_hidden_layers");
        for(std::int64_t layer=0;layer<n("num_hidden_layers");++layer) {
          const auto expected=fixture.view(std::to_string(step)+"."+std::to_string(layer)+".output");
          auto actual=outputs.narrow(1,layer*width,width).contiguous();
          const auto error=(actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>();
          const bool exact=at::equal(actual.view(at::kByte),expected.contiguous().view(at::kByte));
          std::cout<<"graph layer="<<layer<<" call="<<step<<" exact="<<exact<<" max_abs="<<error<<std::endl;
          if(!exact)throw std::runtime_error("captured attention mismatch");
          ++checks;
        }
        continue;
      }
      for (std::int64_t layer = 0; layer < n("num_hidden_layers"); ++layer) {
        const auto key = std::to_string(step) + "." + std::to_string(layer) + ".";
        if (step == 0 && layer == backend.late_layer_start()) {
          backend.write_tail_source(get("source_input"), metadata);
          auto [rows, tail] = backend.prepare_tail(metadata, requests, mapping);
          metadata = std::move(tail);
        }
        // Every layer receives the recorded input, never a previous native output.
        auto actual = backend.forward_low_ratio_layer(layer, get(key + "input"), batch).cpu();
        auto expected = fixture.view(key + "output");
        const bool exact = at::equal(actual.contiguous().view(at::kByte),
                                     expected.contiguous().view(at::kByte));
        std::cout << "layer=" << layer << " call=" << step << " exact=" << exact
                  << " max_abs=" << (actual.to(at::kFloat) - expected.to(at::kFloat))
                                        .abs().max().item<float>() << std::endl;
        if (!exact) {
          if (metadata.sparse_prefill && fixture.contains(key + "kv")) {
            const auto ratio = options.compress_ratios[layer];
            auto swa = ops.dequantize_k_cache_paged(pool.swa_buffer(layer),
                metadata.sparse_prefill->swa_slots(), page);
            at::Tensor kv = swa;
            if (ratio) {
              auto extra = ops.dequantize_k_cache_paged(pool.compressed_buffer(layer),
                  metadata.sparse_prefill->compressed(ratio, metadata.page_table).slots,
                  page / ratio);
              kv = at::cat({extra, swa}, 0);
            }
            const auto diagnostic = [&](const std::string& name, at::Tensor value) {
              auto expected_value = fixture.view(key + name);
              value = value.cpu().reshape(expected_value.sizes());
              std::cout << name << " exact=" << at::equal(value, expected_value)
                        << " max_abs=" << (value.to(at::kFloat) - expected_value.to(at::kFloat))
                                              .abs().max().item<float>() << std::endl;
            };
            diagnostic("kv", kv);
            auto [indices, lens] = metadata.sparse_prefill->indices(ratio,
                metadata.page_table, ratio ? metadata.raw_selected[ratio] : at::Tensor{});
            diagnostic("indices", indices);
            diagnostic("topk_length", lens);
          }
          throw std::runtime_error("connected attention mismatch: " + key);
        }
        ++checks;
      }
    }
    std::cout << checks << " byte-identical connected attention outputs\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
