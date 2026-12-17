// Full published target through the existing ModelRunner and executable.
// Allocation is a fixture boundary: inputs use logical row order, and native
// owns its physical KV/state slots. No scheduler/serving qualification here.
#include "qvac_grid/models/qwen3_5/qwen3_5_executable_model.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_tp_model_worker.h"
#include "qvac_grid/models/dflash/dflash_executable_model.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/managers/scheduler_components/batch_result_processor.h"
#include "qvac_grid/speculative/draft_worker_common.h"
#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <array>
#include <tuple>

using namespace qvac_grid;
namespace {
json::Value read_json(const std::filesystem::path& path) {
  std::ifstream in(path); std::ostringstream text; text << in.rdbuf();
  return json::parse(text.str());
}
std::vector<std::int64_t> ids(const json::Value& value) {
  std::vector<std::int64_t> result;
  for (const auto& v : value.array()) result.push_back(v.integer());
  return result;
}
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& path) : file(path) {}
  at::Tensor get(const std::string& name, bool host = false) const {
    if (!file.tensors().contains(name)) return {};
    const auto& info = file.tensor(name);
    const auto dtype = info.dtype == "BF16" ? at::kBFloat16 : info.dtype == "F32" ? at::kFloat
        : info.dtype == "I32" ? at::kInt : info.dtype == "I64" ? at::kLong : at::kByte;
    TORCH_CHECK(dtype != at::kByte, "unsupported fixture dtype: ", info.dtype);
    auto t = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto bytes = file.data(name);
    TORCH_CHECK(bytes.size() == t.nbytes(), "fixture byte size mismatch");
    std::memcpy(t.data_ptr(), bytes.data(), bytes.size());
    return host ? t : t.to(at::Device(at::kCUDA, 0));
  }
};
bool equal(const at::Tensor& actual, const at::Tensor& expected, const std::string& label) {
  const bool match = actual.scalar_type() == expected.scalar_type() &&
      actual.sizes() == expected.sizes() && at::equal(actual, expected);
  if (!match) {
    std::cerr << label << " differs from T; native=" << actual.sizes() << " T=" << expected.sizes();
    if (actual.sizes() == expected.sizes() && actual.numel())
      std::cerr << " max=" << (actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>();
    std::cerr << '\n';
  }
  return match;
}
struct UnusedDraft final : DFlashModelHooks {
  std::size_t context_layer_count() const override { return 0; }
  const DFlashContextAttention& context_attention(std::size_t) const override { throw std::logic_error("unused"); }
  at::Tensor project_target_hidden(const at::Tensor&) const override { throw std::logic_error("unused"); }
};
// A permissive matcher preserves the existing numerical fixtures while
// exercising the real proposal staging/barrier/traversal/mask pipeline.
struct RecordingGrammar final : TokenConstraint {
  bool barrier_seen = false;
  int depth = 0, masks = 0;
  std::vector<std::int64_t> accepted;
  void accept(std::uint32_t token) override { accepted.push_back(token); }
  bool completed() const override { return false; }
  bool terminated() const override { return false; }
  void fill_bitmask_cpu(at::Tensor& row) override {
    TORCH_CHECK(barrier_seen, "grammar traversed before previous-result barrier");
    ++masks; row.fill_(-1);
  }
  bool accept_speculative(std::uint32_t) override { ++depth; return true; }
  void rollback_speculative(std::uint32_t count) override { depth -= count; }
};
}
int main(int argc, char** argv) {
  if (argc < 4 || argc > 8) return 2;
  bool draft_graphs = false, target_graphs = false, compact_startup = false;
  for (int i = 5; i < argc; ++i) {
    const std::string flag(argv[i]);
    if (flag == "--draft-graphs") draft_graphs = true;
    else if (flag == "--target-graphs") target_graphs = true;
    else if (flag == "--compact-startup") compact_startup = true;
    else return 2;
  }
  const bool sampled_generation = argc >= 5 && std::string(argv[4]) == "--sampled-generation";
  bool multi_round = argc >= 5 && std::string(argv[4]) == "--multi-round";
  const bool with_prefill = multi_round || (argc >= 5 && std::string(argv[4]) == "--prefill-generation");
  const bool with_generation = sampled_generation || with_prefill || (argc >= 5 && std::string(argv[4]) == "--generation");
  const bool with_completion = with_generation || (argc >= 5 && std::string(argv[4]) == "--completion");
  const bool with_draft = with_completion || (argc >= 5 && std::string(argv[4]) == "--draft");
  if (argc >= 5 && !with_draft) return 2;
  if (!c10::cuda::device_count()) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[1]), fixtures(argv[3]);
    const auto args = read_json(fixtures / "server-args.json");
    const auto rounds = (multi_round || sampled_generation)
        ? read_json(fixtures / "rounds.json").at("rounds").integer() : 1;
    multi_round = multi_round || rounds > 1;
    TORCH_CHECK(rounds > 0 && (!multi_round || rounds > 1), "consecutive round fixtures required");
    const auto first = read_json(fixtures / "c1/metadata.json");
    const auto width = first.at("block_size").integer();
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    ModelRuntimeContext context;
    context.model_directory = argv[2]; context.parallel = ParallelConfig::local_tensor_parallel({0});
    context.requested_max_running_requests = args.at("max_running_requests").integer();
    HybridRuntimeOptions options;
    options.context_length = args.at("context_length").integer();
    options.max_total_tokens = args.at("max_total_tokens").is_null()
        ? 0 : args.at("max_total_tokens").integer();
    options.max_running_requests = *context.requested_max_running_requests;
    options.mamba_cache_size = args.at("max_mamba_cache_size").integer();
    options.chunked_prefill_size = args.at("chunked_prefill_size").integer();
    options.max_prefill_tokens = options.chunked_prefill_size;
    options.mem_fraction_static = args.at("mem_fraction_static").number();
    options.disable_radix_cache = true; options.multimodal = true;
    options.speculative_num_steps = 1;
    options.speculative_eagle_topk = 1;
    options.speculative_num_draft_tokens = width;
    options.attention_backend = args.at("attention_backend").string();
    options.linear_attention = {"triton", args.at("linear_attn_decode_backend").string(),
        args.at("linear_attn_prefill_backend").string(), args.at("linear_attn_verify_backend").string()};
    options.random_seed = 0;
    TpModelWorkerStartup startup;
    startup.defer_runtime_initialization = true;
    const auto target_hf = read_json(std::filesystem::path(argv[2]) / "config.json");
    const auto& target_text = target_hf.object().contains("text_config")
        ? target_hf.at("text_config") : target_hf;
    startup.spec_aux_config = resolve_dflash_aux_hidden_state(true, false, [&] {
      return parse_dflash_draft_config(read_json(std::filesystem::path(
          args.at("speculative_draft_model_path").string()) / "config.json"));
    }, target_text.at("num_hidden_layers").integer(),
        target_text.object().contains("num_loops") ? target_text.at("num_loops").integer() : 1);
    TORCH_CHECK(startup.spec_aux_config.dflash_target_layer_ids == ids(first.at("capture_layers")),
        "runner-resolved capture layers differ from T");
    Qwen3_5TpModelWorker target(context, package, options, nullptr, std::move(startup));
    TpModelWorker& target_worker = target;
    auto& runner = target_worker.model_runner();
    const auto& kernels = target.kernels();
    TORCH_CHECK(runner.stage() == ModelRunner::Stage::kInitialized &&
        runner.kv_pools().empty() &&
        !runner.attention_backend() && !runner.decode_graph_runner(),
        "staged target initialized runtime resources before draft construction");
    for (int phase = 0; phase != 3; ++phase) {
      bool rejected = false;
      try {
        if (phase == 0) (void)runner.request_pool();
        else if (phase == 1) target_worker.init_attention_backends();
        else target_worker.init_cuda_graphs();
      } catch (const std::logic_error&) { rejected = true; }
      TORCH_CHECK(rejected && runner.stage() == ModelRunner::Stage::kInitialized,
          "staged target allowed runtime use before allocation");
    }
    TORCH_CHECK(!target.model().speculative(), "external draft target constructed an MTP worker");
    std::unique_ptr<DFlashWorkerV2> block_worker;
    DFlashSelectorHooks* selector = nullptr;
    std::optional<DFlashModelConfig> draft_config;
    if (with_draft) {
      const auto checkpoint = args.at("speculative_draft_model_path").string();
      draft_config = DFlashModelConfig::from_json(read_json(std::filesystem::path(checkpoint) / "config.json"));
      DraftModelOptions execution;
      execution.target_vocab_size = runner.model().vocab_size();
      execution.linear = LinearOptions{.device=device, .kernels=&kernels};
      execution.kernel_selection.architecture = package->manifest().architectures().front();
      execution.kernel_selection.sm_target = package->manifest().target();
      // The runner-only fallback must preserve explicit vocabulary values,
      // including zero. These constructors allocate no parameters or
      // pools.
      for (int variant = 0; variant != 4; ++variant) {
        auto fields = draft_config->hf_config.object();
        if (variant == 0) fields.erase("vocab_size");
        else fields["vocab_size"] = variant == 1 ? json::Value()
            : json::Value(std::int64_t{variant == 2 ? 0 : 257});
        fields["architectures"] = json::Value(json::Value::Array{
            json::Value(std::string("UnknownDraft")), json::Value(std::string("DFlash2DraftModel"))});
        DFlashExecutionOptions metadata_options;
        metadata_options.linear = execution.linear;
        metadata_options.target_vocab_size = execution.target_vocab_size;
        DFlashExecutableModel metadata(runner, DFlashModelConfig::from_json(json::Value(fields)),
            metadata_options, *package);
        TORCH_CHECK(metadata.vocab_size() == (variant < 2 ? execution.target_vocab_size
            : variant == 2 ? 0 : 257), "draft metadata vocabulary fallback differs from T");
        TORCH_CHECK(metadata.architecture() == "DFlash2DraftModel", "draft registry ordering differs");
      }
      ServerArgs launch;
      launch.speculative_algorithm = "DFLASH";
      launch.speculative_draft_model_path = checkpoint;
      launch.speculative_num_draft_tokens = width;
      if (sampled_generation)
        launch.speculative_use_block_verification =
            read_json(fixtures / "sampling-c1.json").at("block_verification").boolean();
      launch.speculative_draft_attention_backend = args.at("speculative_draft_attention_backend").string();
      launch.page_size = 1;
      // A window wider than these fixtures tests private-table startup and
      // rebuild without changing the independently captured attention span.
      if (compact_startup) launch.speculative_draft_window_size = options.context_length;
      // The worker must derive these from the resolved launch and target,
      // including ignoring the checkpoint's shorter absolute context limit.
      launch.context_length = 1;
      execution.target_vocab_size = 1;
      execution.page_size = 7; execution.max_total_tokens = 7;
      execution.attention.draft_attention_backend = "unused";
      block_worker = std::make_unique<DFlashWorkerV2>(kernels, runner, launch,
          *package, execution);
      TORCH_CHECK(block_worker->mask_token_id() == *draft_config->draft.mask_token_id &&
          block_worker->draft_model_runner().max_sequence_length() == runner.max_sequence_length() &&
          block_worker->draft_model_runner().group() == runner.group(),
          "worker-owned startup changed checkpoint mask, target context or group");
    }
    target_worker.alloc_memory_pool();
    auto& state = *runner.state_pools().front();
    TORCH_CHECK(state.speculative_rows() == options.max_running_requests &&
        state.speculative_steps() == width, "target startup omitted speculative snapshots");
    auto& pool = *runner.kv_pools().front();
    // Automatic sizing belongs to the model's shared configurator. The
    // fixture cache must consume the resulting capacity, not the launch cap.
    const auto resolved_tokens = runner.kv_page_count() * runner.kv_page_size();
    TORCH_CHECK(resolved_tokens > 0, "target resolved no KV capacity");
    std::cout << "target resolved KV tokens=" << resolved_tokens
              << " recurrent slots=" << runner.mamba_state_capacity()
              << " request rows=" << runner.state_slots() << '\n';
    UnusedDraft draft;
    DFlashWorkerV2 worker(kernels, draft, pool.layer_router(&kernels), device,
        options.context_length, std::nullopt, 1, width);
    if (with_draft) {
      bool rejected = false;
      try { block_worker->init_attention_backends(); }
      catch (const std::exception&) { rejected = true; }
      TORCH_CHECK(rejected, "draft attention initialized before allocation");
      block_worker->alloc_memory_pool();
      rejected = false;
      try { block_worker->alloc_memory_pool(); }
      catch (const std::exception&) { rejected = true; }
      TORCH_CHECK(rejected, "draft pools allocated twice");
      target_worker.init_attention_backends();
      block_worker->init_attention_backends();
      if (target_graphs) {
        auto init = block_worker->target_cuda_graph_init({1, 8});
        target_worker.init_cuda_graphs(&init);
      } else {
        target_worker.init_cuda_graphs();
      }
      TORCH_CHECK(block_worker->needs_mamba_verify_commit(),
          "worker startup omitted target recurrent verification commit");
      DFlashDraftGraphConfig graph_config;
      TORCH_CHECK(!block_worker->can_capture_draft_cuda_graph(graph_config),
          "disabled draft graphs admitted");
      graph_config.capture_decode_cuda_graph = true;
      graph_config.target_dp_enabled = true;
      TORCH_CHECK(!block_worker->can_capture_draft_cuda_graph(graph_config),
          "DP draft graphs admitted");
      graph_config.target_dp_enabled = false;
      // Exercise the real post-backend memory probe. This eager fixture does
      // not capture graphs and makes no graph/performance qualification claim.
      (void)block_worker->can_capture_draft_cuda_graph(graph_config);
      if (draft_graphs) {
        block_worker->init_cuda_graphs(graph_config, {1, 8}, true);
        TORCH_CHECK(block_worker->draft_model_runner().decode_graph_runner(),
            "fixture requires admitted draft graph capture");
      } else {
        TORCH_CHECK(block_worker->maybe_init_selector_capture_tail(8, true),
            "worker declined dense selector capture");
      }
      TORCH_CHECK(block_worker->draft_sampler(), "worker omitted admitted selector sampler");
      block_worker->draft_sampler()->out.fill_(-1);
      rejected = false;
      try { block_worker->init_selector_capture_tail(8, true); }
      catch (const std::exception&) { rejected = true; }
      TORCH_CHECK(rejected, "worker registered duplicate selector capture tail");
      auto& dr = block_worker->draft_model_runner();
      if (!draft_graphs) {
        graph_config.target_dp_enabled = true;
        block_worker->init_cuda_graphs(graph_config, {}, true);
        TORCH_CHECK(dr.stage() == ModelRunner::Stage::kCudaGraphs && !dr.decode_graph_runner(),
            "DP startup captured draft graphs instead of warming the eager selector");
      }
      TORCH_CHECK((dr.request_pool() == runner.request_pool()) == !compact_startup,
          "DFLASH request-table ownership differs from T");
      TORCH_CHECK(dr.kv_pools().front() != runner.kv_pools().front(), "draft aliases target KV storage");
      TORCH_CHECK(dr.state_slots() == runner.state_slots() &&
          dr.kv_page_count() == runner.kv_page_count() && dr.kv_page_size() == runner.kv_page_size(),
          "draft did not adopt target-resolved pool capacities");
      rejected = false;
      try { runner.model().set_speculative_draft_layout(dr.model().draft_memory_layout()); }
      catch (const std::exception&) { rejected = true; }
      TORCH_CHECK(rejected, "target accepted late draft geometry after pool sizing");
      selector = block_worker->selector();
      TORCH_CHECK(selector, "full draft fixture requires the selector checkpoint");
    } else {
      target_worker.init_attention_backends();
      target_worker.init_cuda_graphs();
    }
    TORCH_CHECK(target_worker.info().kv_page_count == runner.kv_page_count() &&
        target_worker.info().max_running_requests + 1 == runner.state_slots() &&
        target_worker.info().memory_usage &&
        runner.stage() == ModelRunner::Stage::kCudaGraphs,
        "staged target did not publish resolved pool/graph information");
    const auto result_copy_stream = c10::cuda::getStreamFromPool(false, device.index());
    AsyncD2HCopyWorker result_copy_worker(device);
    bool needs_cpu_seq_lens = true;
    if (block_worker) {
      const auto backends = block_worker->spec_v2_attn_backends();
      TORCH_CHECK(backends[0] == runner.attention_backend() &&
          backends[1] == block_worker->draft_model_runner().attention_backend(),
          "worker did not expose target and draft attention backends in T order");
      needs_cpu_seq_lens = decide_needs_cpu_seq_lens(backends);
      // This fixture uses a sync-free full/linear target and an FA3 draft.
      TORCH_CHECK(!needs_cpu_seq_lens, "fixture unexpectedly requires host-length readback");
    }
    bool ok = true;
    for (const auto bs : {1, 8}) {
      std::vector<SpecDecodeStats> request_stats(bs);
      using RecordedForward = std::tuple<ScheduleBatch, ForwardBatch, SamplingBatchInfo>;
      std::array<std::shared_ptr<RecordedForward>, 2> batch_record_buf;
      std::size_t batch_record_ct = 0;
      RecordForwardBatch record_batch = [&](const auto& b, const auto& p, const auto& s) {
        batch_record_ct = (batch_record_ct + 1) % batch_record_buf.size();
        batch_record_buf[batch_record_ct] = std::make_shared<RecordedForward>(b, p, s);
      };
      std::optional<DFlashDraftInputV2> prefilled;
      std::unique_ptr<FutureMap> future;
      std::vector<std::int64_t> relay_rows(bs);
      std::iota(relay_rows.begin(), relay_rows.end(), 1);
      const auto relay_slots = at::tensor(relay_rows, at::kLong).to(device);
      if (multi_round)
        future = std::make_unique<FutureMap>(device,
            runner.request_pool()->req_to_token().size(0), needs_cpu_seq_lens);
      HybridPrefixCacheConfig cache_config;
      cache_config.kv_slots = resolved_tokens - pool.page_size();
      cache_config.page_size = pool.page_size();
      cache_config.mamba_slots = runner.mamba_state_capacity();
      cache_config.enable_radix = false;
      cache_config.decode_alloc_reserve = 2 * width;
      HybridPrefixCache cache(cache_config, {
          [&](auto src, auto dst) { runner.copy_recurrent_slot(src, dst); },
          [&](auto slot) { runner.clear_recurrent_slot(slot); }});
      std::vector<HybridCacheRequest> requests(bs);
      std::vector<HybridCacheRequest*> rows;
      for (auto& request : requests) rows.push_back(&request);
      for (std::int64_t round = 0; round < rounds; ++round) {
      const auto round_root = round == 0 ? fixtures : fixtures / ("round-" + std::to_string(round));
      const auto directory = round_root / ("c" + std::to_string(bs));
      TORCH_CHECK(std::filesystem::exists(directory / "complete"), "incomplete fixture");
      const auto metadata = read_json(directory / "metadata.json");
      TORCH_CHECK(metadata.at("block_size").integer() == width, "block width changed");
      Fixture input(directory / "input.safetensors");
      auto prefix = input.get("prefix_lens", true).to(at::kLong);
      std::optional<FutureMap::SeqLens> resolved_relay;
      if (round > 0) {
        TORCH_CHECK(prefilled, "missing prior native round result");
        resolved_relay = future->resolve_seq_lens_cpu(&*prefilled, relay_rows);
        const auto& resolved = *resolved_relay;
        ok &= equal(resolved.seq_lens, input.get("prefix_lens").to(at::kLong), "consecutive relayed lengths");
        if (needs_cpu_seq_lens) {
          prefix = resolved.seq_lens_cpu;
          TORCH_CHECK(resolved.seq_lens_sum == prefix.sum().item<std::int64_t>(),
              "relayed host length sum differs");
        } else {
          TORCH_CHECK(!resolved.seq_lens_cpu.defined() && !resolved.seq_lens_sum,
              "device-only backend policy unexpectedly read host lengths");
          // Physical placement is host-owned; use the preceding result's
          // already-processed request commits, never an oracle or device readback.
          std::vector<std::int64_t> committed_host;
          for (const auto& request : requests) committed_host.push_back(request.kv_committed_len);
          prefix = at::tensor(committed_host, at::kLong);
        }
      }
      DFlashDraftInputV2 allocation_input;
      if (multi_round) {
        if (round == 0) {
          std::vector<HybridExtendRow> extend;
          for (int row = 0; row < bs; ++row) {
            cache.match(requests[row], {}, 0);
            cache.admit(requests[row]);
            extend.push_back({&requests[row], 0, prefix[row].item<std::int64_t>()});
          }
          (void)cache.prepare_extend(extend);
        }
        for (int row = 0; row < bs; ++row) {
          TORCH_CHECK(requests[row].kv_committed_len == prefix[row].item<std::int64_t>(),
              "allocator committed length differs from worker publication");
        }
        ScheduleBatch scheduled;
        for (int row = 0; row < bs; ++row) scheduled.reqs.push_back(std::make_shared<Req>());
        const auto top_ks = sampled_generation
            ? ids(read_json(round_root / ("sampling-c" + std::to_string(bs) + ".json")).at("top_ks"))
            : std::vector<std::int64_t>(bs, 1);
        SpecDecodePreparation preparation{cache, rows, top_ks, {}};
        preparation.block_size = width;
        preparation.row_capacity = runner.request_pool()->req_to_token().size(1);
        preparation.headroom_pages = 2;  // default
        preparation.device = device;
        // Exercise both caller-stream and separate-plan-stream preparation.
        const auto plan_stream = c10::cuda::getStreamFromPool(false, device.index());
        if (compact_startup) preparation.plan_stream = &plan_stream;
        preparation.tokens_fit = [&](auto needed) { return needed <= cache.available_kv(); };
        preparation.publish_locations = [&] {
          for (int row = 0; row < bs; ++row) {
            TORCH_CHECK(requests[row].decode_batch_idx == round,
                "decode counter advanced before placement");
            if (round == 0)
              runner.begin_external_sequence(row + 1, requests[row].mamba, 0);
            runner.assign_kv_locations(row + 1, 0, requests[row].kv);
          }
        };
        scheduled.spec_info = std::make_shared<DFlashDraftInputV2>(std::move(allocation_input));
        const auto lengths = scheduled.prepare_for_spec_decode(preparation);
        allocation_input = std::move(*std::static_pointer_cast<DFlashDraftInputV2>(scheduled.spec_info));
        TORCH_CHECK(scheduled.seq_lens_sum == prefix.sum().item<std::int64_t>(),
            "decode preparation published reserved rather than committed lengths");
        for (int row = 0; row < bs; ++row) {
          TORCH_CHECK(requests[row].decode_batch_idx == round + 1 &&
              scheduled.seq_lens[row] == requests[row].kv_committed_len,
              "decode preparation counters or committed lengths differ");
        }
      }
      std::vector<std::int64_t> locations, prefix_locations, writes, state_slots;
      ForwardBatch committed;
      committed.device = device; committed.batch_size = bs; committed.forward_mode = ForwardMode::DECODE;
      std::int64_t next_location = pool.page_size();
      for (int row = 0; row < bs; ++row) {
        const auto n = prefix[row].item<std::int64_t>();
        std::vector<std::int32_t> loc;
        if (multi_round) {
          loc.assign(requests[row].kv.begin(), requests[row].kv.begin() + n + width);
        } else if (round > 0) {
          const auto& existing = runner.request_token_locations(row + 1);
          TORCH_CHECK(static_cast<std::int64_t>(existing.size()) >= n + width, "fixture reservation exhausted");
          loc.assign(existing.begin(), existing.begin() + n + width);
        } else if (with_prefill) {
          // EXTEND consumes the scheduler's host placement as well as the
          // device request table. Own disjoint pages here and use that same
          // external-sequence contract; begin_kv_sequence has no host mirror.
          loc.resize(n + rounds * width);
          std::iota(loc.begin(), loc.end(), static_cast<std::int32_t>(next_location));
          next_location += ((n + rounds * width + pool.page_size() - 1) / pool.page_size()) * pool.page_size();
          TORCH_CHECK(next_location <= resolved_tokens, "fixture exceeds KV capacity");
          runner.begin_external_sequence(row + 1, row + 1, 0);
          runner.clear_recurrent_slot(row + 1);
          runner.assign_kv_locations(row + 1, 0, loc);
          TORCH_CHECK(runner.request_token_locations(row + 1).size() == loc.size(),
              "fixture prompt placement is missing");
          loc.resize(n + width);
        } else {
          TORCH_CHECK(runner.begin_kv_sequence(row + 1, n + width, &loc), "fixture allocation failed");
        }
        locations.insert(locations.end(), loc.begin(), loc.end());
        prefix_locations.insert(prefix_locations.end(), loc.begin(), loc.begin() + n);
        writes.insert(writes.end(), loc.begin() + n, loc.end());
        state_slots.push_back(runner.recurrent_state_slot(row + 1));
        committed.req_pool_indices_cpu.push_back(row + 1);
        committed.seq_lens_cpu.push_back(n);
        committed.seq_lens_sum += n;
      }
      const auto tensor = [&](const std::vector<std::int64_t>& v) { return at::tensor(v, at::kLong).to(device); };
      auto slots = tensor(state_slots), before_locs = tensor(prefix_locations), all_locs = tensor(locations);
      const auto state_layers = ids(metadata.at("state_layers")), full_layers = ids(metadata.at("full_layers"));
      if (with_prefill && round == 0) {
        const auto pc = fixtures / ("prefill-c" + std::to_string(bs));
        const auto pm = read_json(pc / "metadata.json");
        Fixture pi(pc / "input.safetensors"), po(pc / "output.safetensors");
        ScheduleBatch scheduled;
        scheduled.forward_mode = ForwardMode::EXTEND;
        scheduled.reqs.resize(bs); scheduled.num_prefill_reqs = bs;
        scheduled.req_pool_indices = committed.req_pool_indices_cpu;
        scheduled.seq_lens = committed.seq_lens_cpu;
        scheduled.capture_hidden_mode = CaptureHiddenMode::FULL;
        scheduled.extend_seq_lens = std::vector<std::int32_t>{};
        scheduled.extend_prefix_lens = std::vector<std::int32_t>{};
        for (const auto& n : pm.at("extend_lens").array())
          scheduled.extend_seq_lens->push_back(n.integer());
        for (const auto& n : pm.at("prefix_lens").array()) {
          TORCH_CHECK(n.integer() == 0, "prompt fixture must start without cached state");
          scheduled.extend_prefix_lens->push_back(n.integer());
        }
        const auto prompt_ids = pi.get("input_ids", true).to(at::kLong);
        scheduled.input_ids.assign(prompt_ids.data_ptr<std::int64_t>(),
            prompt_ids.data_ptr<std::int64_t>() + prompt_ids.numel());
        scheduled.out_cache_loc = prefix_locations;
        auto prompt = ForwardBatch::init_new(scheduled, device);
        prompt.mrope_positions = pi.get("mrope_positions");
        ok &= equal(prompt.seq_lens.to(at::kLong), pi.get("seq_lens").to(at::kLong), "prompt lengths");
        ok &= equal(prompt.positions, pi.get("positions"), "prompt positions");
        ModelRunnerOutput output;
        if (!multi_round) {
          output = runner.forward(prompt);
          ok &= equal(output.logits_output.next_token_logits, po.get("logits"), "prompt logits");
          ok &= equal(output.logits_output.hidden_states, po.get("hidden"), "prompt captures");
        }
        ResolvedSamplingParameters params; params.top_k = 1;
        std::vector<SamplingRow> rows(bs);
        for (int row = 0; row < bs; ++row) {
          rows[row].params = &params; rows[row].position = scheduled.seq_lens[row] - 1;
        }
        SamplingBatchInfo sampling(rows, runner.model().vocab_size(), device, nullptr, false);
        DFlashPrefillCompletionInput completion;
        completion.draft_cache_locs = prompt.out_cache_loc;
        int publications = 0;
        completion.on_publish = [&](const at::Tensor& lengths) {
          ++publications;
          ok &= equal(lengths, prompt.seq_lens, "prefill publication");
          if (future) future->publish(relay_slots, lengths);
        };
        DFlashPrefillCompletionOutput completed;
        std::unique_ptr<Sampler::Pending> pending;
        if (multi_round) {
          prompt.capture_hidden_mode = CaptureHiddenMode::NULL_MODE;
          DFlashGenerationInput generation;
          generation.prefill = completion;
          int cache_waits = 0;
          generation.wait_for_fused_hicache_load = [&] {
            TORCH_CHECK(publications == 0, "prefill cache wait ran after publication");
            ++cache_waits;
          };
          auto output = isolated_speculative_forward(scheduled, prompt, sampling,
              [&](auto& b, auto& p, const auto& snapshot) {
                return block_worker->forward_batch_generation(b, p, snapshot,
                    runner.sampler(), generation);
              }, record_batch);
          TORCH_CHECK(cache_waits == 1 && !scheduled.spec_info &&
              !output.accept_lens.defined() && !output.speculative_num_draft_tokens &&
              output.can_run_cuda_graph == output.target_output.can_run_graph,
              "prefill generation result differs from T");
          auto next = std::dynamic_pointer_cast<DFlashDraftInputV2>(output.next_draft_input);
          TORCH_CHECK(next && next->bonus_tokens.is_same(output.next_token_ids) &&
              next->new_seq_lens.is_same(output.new_seq_lens), "prefill result lost relay aliases");
          auto retained_result = std::make_shared<GenerationBatchResult>(std::move(output));
          auto handoff_batch = prompt;
          SpeculativeResultHandoff handoff;
          handoff.needs_cpu_seq_lens = needs_cpu_seq_lens;
          handoff.future_map = future.get();
          handoff.forward_stream = c10::cuda::getCurrentCUDAStream(device.index());
          handoff.copy_stream = result_copy_stream;
          handoff.async_d2h_worker = &result_copy_worker;
          handoff_speculative_result(scheduled, handoff_batch, retained_result, handoff);
          TORCH_CHECK(scheduled.spec_info == next && scheduled.input_ids.empty(),
              "scheduler prefill handoff lost next state");
          retained_result->synchronize_copy();
          output = std::move(*retained_result);
          output.synchronize_copy();
          ok &= equal(output.next_token_ids, next->bonus_tokens.cpu(), "prefill host result");
          TORCH_CHECK(next->bonus_tokens.is_cuda() && output.new_seq_lens.is_cuda(),
              "prefill readback moved the device relay");
          completed = {std::move(output.target_output), std::move(output.next_token_ids),
              std::move(output.new_seq_lens), std::move(*next), std::move(output.pending_sample)};
          TORCH_CHECK(prompt.capture_hidden_mode == CaptureHiddenMode::NULL_MODE,
              "worker changed caller capture mode");
          ok &= equal(completed.target_output.logits_output.next_token_logits,
              po.get("logits"), "worker prompt logits");
          pending = std::move(completed.pending_sample);
        } else {
          pending = runner.sampler().launch(output.logits_output.next_token_logits, sampling);
          completion.next_token_ids = pending->token_ids;
          completed = block_worker->complete_prefill(std::move(output), prompt, completion);
        }
        TORCH_CHECK(publications == 1 && !completed.target_output.logits_output.hidden_states.defined(),
            "prefill must publish once and consume captures");
        prefilled = std::move(completed.next_draft_input);
        // Preserve the target sampler's normal pending-result lifetime.
        TORCH_CHECK(pending, "prefill lost pending target sample");
        const auto sampled = runner.sampler().collect(*pending);
        const auto device_ids = completed.next_token_ids.cpu();
        TORCH_CHECK(sampled.size() == static_cast<std::size_t>(bs), "prefill sample row count");
        for (int row = 0; row < bs; ++row)
          TORCH_CHECK(sampled[row].token_id == device_ids[row].item<std::int64_t>(),
              "prefill host/device sample differs");
      }
      for (std::size_t i = 0; i < state_layers.size(); ++i) {
        Fixture f(directory / ("state-" + std::to_string(state_layers[i]) + "-before.safetensors"));
        if (with_prefill || round > 0) {
          ok &= equal(state.gdn_convolution_state(i).index_select(0, slots), f.get("conv"), "prefilled conv");
          ok &= equal(state.gdn_temporal_state(i).index_select(0, slots), f.get("temporal"), "prefilled temporal");
        } else {
          state.gdn_convolution_state(i).index_copy_(0, slots, f.get("conv"));
          state.gdn_temporal_state(i).index_copy_(0, slots, f.get("temporal"));
        }
      }
      for (std::size_t i = 0; i < full_layers.size(); ++i) {
        Fixture f(directory / ("kv-" + std::to_string(full_layers[i]) + "-before.safetensors"));
        if (with_prefill || round > 0) {
          ok &= equal(pool.gather_key(i, before_locs), f.get("key"), "prefilled target key");
          ok &= equal(pool.gather_value(i, before_locs), f.get("value"), "prefilled target value");
        } else pool.store(i, before_locs, f.get("key"), f.get("value"));
      }
      committed.input_ids = input.get("input_ids"); committed.positions = input.get("positions");
      committed.mrope_positions = input.get("mrope_positions");
      committed.req_pool_indices = tensor(committed.req_pool_indices_cpu);
      committed.seq_lens = prefix.to(device);
      at::Tensor anchors, published;
      int publications = 0;
      const auto on_publish = [&](const at::Tensor& lengths) {
        published = lengths.clone(); ++publications;
        if (future) future->publish(relay_slots, lengths);
      };
      if (with_draft) {
        auto& dr = block_worker->draft_model_runner();
        auto& dp = *dr.kv_pools().front();
        const auto dc = round_root / ("draft-c" + std::to_string(bs));
        TORCH_CHECK(std::filesystem::exists(dc / "complete"), "incomplete draft fixture");
        Fixture di(dc / "input.safetensors");
        // These fixtures have no trimmed prefix. Reject other
        // fixtures instead of substituting a different attention window.
        TORCH_CHECK(at::equal(di.get("prefix_lens"), committed.seq_lens),
            "full draft fixture requires an untrimmed prefix");
        for (std::int64_t layer = 0; layer < draft_config->num_layers; ++layer) {
          Fixture f(dc / ("kv-" + std::to_string(layer) + "-before.safetensors"));
          if (with_prefill || round > 0) {
            ok &= equal(dp.gather_key(layer, before_locs), f.get("key"), "prefilled draft key");
            ok &= equal(dp.gather_value(layer, before_locs), f.get("value"), "prefilled draft value");
          } else dp.store(layer, before_locs, f.get("key"), f.get("value"));
        }
        anchors = di.get("input_ids").view({bs, width}).select(1, 0);
        if (with_prefill || round > 0) {
          ok &= equal(prefilled->bonus_tokens, anchors, "prefill bonus");
          anchors = prefilled->bonus_tokens;
        }
        if (multi_round && !with_prefill && round == 0) {
          future->publish(relay_slots, committed.seq_lens);
          future->stash_bonus_tokens(relay_slots, anchors);
        }
        if (!with_generation) {
          auto block = block_worker->prepare_draft_block(
              anchors, committed.seq_lens,
              committed.req_pool_indices, runner.request_pool()->req_to_token(),
              *draft_config->draft.mask_token_id);
          ok &= equal(block.ids.flatten(), di.get("input_ids"), "draft mask block");
          ok &= equal(block.positions.flatten(), di.get("positions"), "draft positions");
          auto embeds = runner.model().get_input_embeddings().forward(block.ids.flatten());
          ok &= equal(embeds, di.get("input_embeds"), "borrowed target embeddings");
          DFlashDraftForwardInput df;
          df.block = block; df.input_embeds = embeds; df.prefix_lens = committed.seq_lens;
          df.req_pool_indices = committed.req_pool_indices; df.batch_seq_lens_cpu = prefix;
          df.use_compact_draft_cache = compact_startup;
          df.target_req_to_token = runner.request_pool()->req_to_token();
          auto draft_batch = block_worker->prepare_draft_forward(dr, df,
              dr.attention_backend()->create_plan(false));
          auto proposed = block_worker->forward_selector_draft(dr, draft_batch, block,
              *selector, nullptr, false);
          Fixture dout(dc / "output.safetensors");
          ok &= equal(proposed.hidden_states, dout.get("hidden"), "real draft hidden");
          ok &= equal(proposed.draft_tokens.flatten(), committed.input_ids, "real draft proposals");
          for (std::int64_t layer = 0; layer < draft_config->num_layers; ++layer) {
            const auto label = "kv-" + std::to_string(layer);
            Fixture f(dc / (label + "-after.safetensors"));
            ok &= equal(dp.gather_key(layer, all_locs), f.get("key"), "draft " + label + " key");
            ok &= equal(dp.gather_value(layer, all_locs), f.get("value"), "draft " + label + " value");
          }
          // The target consumes the actual native proposals, never oracle IDs.
          committed.input_ids = proposed.draft_tokens.flatten();
        }
      }
      ForwardBatch batch;
      ModelRunnerOutput result;
      std::optional<DFlashVerifyCompletionOutput> generated;
      if (with_generation) {
        DFlashDecodeInput decode;
        TORCH_CHECK(block_worker->mask_token_id() == *draft_config->draft.mask_token_id,
            "startup mask ID differs from T checkpoint");
        decode.on_publish = on_publish;
        auto next = (with_prefill || round > 0) ? std::move(*prefilled)
            : make_draft_input_v2(anchors, committed.seq_lens);
        if (multi_round) {
          next.nxt_kv_lens_cpu = allocation_input.nxt_kv_lens_cpu;
          next.nxt_kv_lens_sum = allocation_input.nxt_kv_lens_sum;
          // Only the shared relay supplies the next forward's device state.
          next.future_indices = relay_slots;
          if (!resolved_relay) resolved_relay = future->resolve_seq_lens_cpu(&next, relay_rows);
          committed.seq_lens = resolved_relay->seq_lens;
          future->resolve_spec_extras(&next);
        }
        // No oracle proposals/positions may enter the composed worker.
        auto source = committed;
        source.input_ids = at::Tensor{}; source.positions = at::Tensor{}; source.mrope_positions = at::Tensor{};
        std::vector<RecordingGrammar> grammars(bs);
        std::vector<TokenConstraint*> grammar_rows(bs);
        for (int row = 0; row < bs; ++row) grammar_rows[row] = &grammars[row];
        int barriers = 0;
        const bool constrained = round % 2 == 0;
        decode.grammar_barrier = [&] {
          ++barriers;
          for (auto& grammar : grammars) grammar.barrier_seen = true;
        };
        std::vector<ResolvedSamplingParameters> parameters(bs);
        std::vector<SamplingRow> sampling_rows(bs);
        std::uint64_t proposal_seed = 0, accept_seed = 0;
        for (int row = 0; row < bs; ++row) {
          parameters[row].top_k = 1;
          sampling_rows[row].params = &parameters[row];
          sampling_rows[row].constraint = constrained ? grammar_rows[row] : nullptr;
        }
        if (sampled_generation) {
          const auto sampling = read_json(round_root / ("sampling-c" + std::to_string(bs) + ".json"));
          for (int row = 0; row < bs; ++row) {
            parameters[row].temperature = sampling.at("temperatures").array()[row].number();
            parameters[row].top_k = sampling.at("top_ks").array()[row].integer();
            if (sampling.object().contains("top_ps"))
              parameters[row].top_p = sampling.at("top_ps").array()[row].number();
          }
          proposal_seed = sampling.at("proposal_seed").integer();
          accept_seed = sampling.at("accept_seed").integer();
          // Non-allocator fixtures carry the same host metadata explicitly.
          if (!multi_round) {
            next.max_top_k = sampling.object().contains("max_top_k") && !sampling.at("max_top_k").is_null()
                ? sampling.at("max_top_k").integer() : (std::int64_t{1} << 30);
            if (sampling.object().contains("uniform_top_k_value") && !sampling.at("uniform_top_k_value").is_null())
              next.uniform_top_k_value = sampling.at("uniform_top_k_value").integer();
          }
        }
        if (multi_round) {
          next.max_top_k = allocation_input.max_top_k;
          next.uniform_top_k_value = allocation_input.uniform_top_k_value;
        }
        SamplingBatchInfo snapshot(sampling_rows, runner.model().vocab_size(), device, nullptr, false);
        // The penalty orchestrator is removed before either scheduling mode
        // reaches this worker. These deliberately nonzero frozen penalties must
        // not change verify logits, greedy tokens or sampled acceptance.
        snapshot.penalties.frequency = at::full({bs, snapshot.vocab_size}, 0.25F,
            at::TensorOptions().device(device).dtype(at::kFloat));
        snapshot.penalties.scaling = at::full_like(snapshot.penalties.frequency, 1.75F);
        Sampler sampler(kernels, device, accept_seed, SamplingBackend::kFlashInfer);
        if (sampled_generation) at::manual_seed(proposal_seed);
        ScheduleBatch scheduled;
        scheduled.spec_info = std::make_shared<DFlashDraftInputV2>(std::move(next));
        const auto retained_input = scheduled.spec_info;
        DFlashGenerationInput generation;
        generation.decode = decode;
        generation.wait_for_fused_hicache_load = [] {
          TORCH_CHECK(false, "decode must not wait on prefill cache load");
        };
        auto output = isolated_speculative_forward(scheduled, source, snapshot,
            [&](auto& b, auto& p, const auto& sampling) {
              return block_worker->forward_batch_generation(b, p, sampling, sampler, generation);
            }, record_batch);
        auto relay = std::dynamic_pointer_cast<DFlashDraftInputV2>(output.next_draft_input);
        TORCH_CHECK(scheduled.spec_info == retained_input && relay &&
            output.next_draft_input != retained_input &&
            output.speculative_num_draft_tokens == width && !output.pending_sample &&
            output.next_token_ids.dim() == 1 && output.accept_lens.scalar_type() == at::kInt &&
            relay->new_seq_lens.is_same(output.new_seq_lens) &&
            output.can_run_cuda_graph == output.target_output.can_run_graph,
            "decode generation result differs from T");
        DFlashAcceptOutput accepted;
        accepted.out_tokens = output.next_token_ids.view({bs, width});
        accepted.commit_lens = output.accept_lens;
        accepted.new_seq_lens = output.new_seq_lens;
        accepted.bonus = relay->bonus_tokens;
        auto retained_result = std::make_shared<GenerationBatchResult>(std::move(output));
        auto handoff_batch = source;
        SpeculativeResultHandoff handoff;
        handoff.needs_cpu_seq_lens = needs_cpu_seq_lens;
        handoff.future_map = future.get();
        handoff.forward_stream = c10::cuda::getCurrentCUDAStream(device.index());
        handoff.copy_stream = result_copy_stream;
        handoff.async_d2h_worker = &result_copy_worker;
        handoff_speculative_result(scheduled, handoff_batch, retained_result, handoff);
        TORCH_CHECK(scheduled.spec_info == relay && scheduled.input_ids.empty(),
            "scheduler decode handoff lost next state");
        retained_result->synchronize_copy();
        output = std::move(*retained_result);
        output.synchronize_copy();
        ok &= equal(output.next_token_ids, accepted.out_tokens.flatten().cpu(), "decode host tokens");
        ok &= equal(output.accept_lens, accepted.commit_lens.cpu(), "decode host commit lengths");
        TORCH_CHECK(output.new_seq_lens.is_cuda() && relay->bonus_tokens.is_cuda(),
            "decode readback moved the device relay");
        std::vector<std::int64_t> host_committed(bs);
        std::vector<SpecDecodeResultRow> result_rows;
        std::vector<GrammarResultRow> grammar_result_rows;
        for (int row = 0; row < bs; ++row) {
          host_committed[row] = prefix[row].item<std::int64_t>();
          result_rows.push_back({true, constrained, &request_stats[row], [&, row](auto count) {
            host_committed[row] += count;
            if (multi_round) requests[row].kv_committed_len += count;
          }});
          grammar_result_rows.push_back({constrained ? &grammars[row] : nullptr, true, false, {}});
        }
        SpecDecodeResultServices services;
        services.advance_grammar_fsm = [&] {
          advance_grammar_fsm(output, ForwardMode::DECODE, constrained, grammar_result_rows);
        };
        // The barrier may run before result collection. Repeating it through
        // the processor must never accept the same committed tokens twice.
        services.advance_grammar_fsm();
        const auto predicted = resolve_spec_v2_tokens(output, result_rows, services);
        const auto host_lengths = output.new_seq_lens.cpu();
        for (int row = 0; row < bs; ++row) {
          const auto count = output.accept_lens[row].item<std::int64_t>();
          TORCH_CHECK(host_committed[row] == host_lengths[row].item<std::int64_t>() &&
              predicted[row].size() == static_cast<std::size_t>(count) &&
              request_stats[row].spec_verify_ct == round + 1,
              "host result processing lost a KV commit or verify count");
          ok &= equal(at::tensor(predicted[row], at::kLong),
              output.next_token_ids.narrow(0, row * width, count), "visible accepted tokens");
          TORCH_CHECK(grammars[row].accepted == (constrained ? predicted[row] : std::vector<std::int64_t>{}),
              "grammar barrier lost or duplicated committed tokens");
        }
        TORCH_CHECK(output.num_correct_drafts == output.accept_lens.sum().item<std::int64_t>() - bs,
            "host result processing changed raw acceptance metrics");
        generated = DFlashVerifyCompletionOutput{std::move(output.target_output),
            std::move(accepted), std::move(*relay)};
        TORCH_CHECK(barriers == (constrained ? 1 : 0), "sampling binding changed grammar barrier count");
        for (const auto& grammar : grammars)
          TORCH_CHECK(grammar.depth == 0 && grammar.masks == (constrained ? width : 0),
              "sampling binding lost grammar rows or rollback");
        result = generated->target_output;
        ok &= equal(source.seq_lens, committed.seq_lens, "unchanged committed device lengths");
        TORCH_CHECK(source.seq_lens_cpu == committed.seq_lens_cpu,
            "decode mutated scheduler host lengths");
      } else {
        batch = worker.prepare_target_verify(committed, committed.input_ids, committed.positions,
            tensor(writes), runner.attention_backend()->create_plan(false), {});
        result = worker.forward_target_verify(runner, batch);
      }
      Fixture expected(directory / "output.safetensors");
      ok &= equal(result.logits_output.next_token_logits, expected.get("logits"), "logits");
      if (!with_generation) ok &= equal(result.logits_output.hidden_states, expected.get("hidden"), "captures");
      ok &= equal(result.logits_output.next_token_logits.argmax(-1), expected.get("tokens"), "greedy tokens");
      for (std::size_t i = 0; i < state_layers.size(); ++i) {
        const auto label = "state-" + std::to_string(state_layers[i]);
        Fixture f(directory / (label + "-after.safetensors"));
        if (!with_generation) {
          ok &= equal(state.gdn_convolution_state(i).index_select(0, slots), f.get("conv"), label + " working conv");
          ok &= equal(state.gdn_temporal_state(i).index_select(0, slots), f.get("temporal"), label + " working temporal");
        }
        ok &= equal(state.gdn_intermediate_temporal(i).narrow(0, 0, bs), f.get("intermediate_ssm"), label + " snapshots");
        ok &= equal(state.gdn_intermediate_convolution_windows(i).narrow(0, 0, bs), f.get("intermediate_conv"), label + " conv windows");
      }
      for (std::size_t i = 0; i < full_layers.size(); ++i) {
        const auto label = "kv-" + std::to_string(full_layers[i]);
        Fixture f(directory / (label + "-after.safetensors"));
        ok &= equal(pool.gather_key(i, all_locs), f.get("key"), label + " key");
        ok &= equal(pool.gather_value(i, all_locs), f.get("value"), label + " value");
      }
      if (with_completion) {
        TORCH_CHECK(std::filesystem::exists(directory / "completion-complete"), "incomplete round fixture");
        DFlashVerifyCompletionInput completion;
        completion.candidates = committed.input_ids.view({bs, width});
        completion.prefix_lens = committed.seq_lens;
        completion.positions = batch.positions;
        completion.draft_cache_locs = tensor(writes);
        completion.req_pool_indices = committed.req_pool_indices;
        completion.target_attention_backend = runner.attention_backend();
        completion.need_mamba_verify_commit = true;
        // Decode supplies no tracking indices; do not invent checkpoint writes.
        completion.on_publish = on_publish;
        auto completed = with_generation ? std::move(*generated)
            : block_worker->complete_verify_greedy(std::move(result), completion);
        Fixture f(directory / "completion.safetensors");
        const auto& accepted = completed.acceptance;
        ok &= equal(accepted.out_tokens.flatten(), f.get("tokens"), "committed tokens");
        ok &= equal(accepted.commit_lens, f.get("commit_lens"), "commit lengths");
        ok &= equal(accepted.new_seq_lens, f.get("new_seq_lens"), "committed lengths");
        ok &= equal(completed.next_draft_input.bonus_tokens, f.get("bonus"), "next bonus");
        ok &= equal(completed.next_draft_input.new_seq_lens, f.get("next_seq_lens"), "next lengths");
        TORCH_CHECK(publications == 1, "completion must publish once");
        ok &= equal(published, f.get("published"), "published lengths");
        TORCH_CHECK(!completed.target_output.logits_output.hidden_states.defined(), "completion retained captures");
        for (std::size_t i = 0; i < state_layers.size(); ++i) {
          const auto label = "state-" + std::to_string(state_layers[i]);
          Fixture state_after(directory / (label + "-committed.safetensors"));
          ok &= equal(state.gdn_convolution_state(i).index_select(0, slots), state_after.get("conv"), label + " committed conv");
          ok &= equal(state.gdn_temporal_state(i).index_select(0, slots), state_after.get("temporal"), label + " committed temporal");
        }
        auto& dp = *block_worker->draft_model_runner().kv_pools().front();
        for (std::int64_t layer = 0; layer < draft_config->num_layers; ++layer) {
          const auto label = "draft-kv-" + std::to_string(layer);
          Fixture kv_after(directory / (label + "-committed.safetensors"));
          ok &= equal(dp.gather_key(layer, all_locs), kv_after.get("key"), label + " committed key");
          ok &= equal(dp.gather_value(layer, all_locs), kv_after.get("value"), label + " committed value");
        }
        if (multi_round) {
          const auto lengths = accepted.new_seq_lens.cpu().contiguous();
          for (int row = 0; row < bs; ++row)
            TORCH_CHECK(requests[row].kv_committed_len == lengths.data_ptr<std::int64_t>()[row],
                "host commit differs from device publication");
          prefilled = std::move(completed.next_draft_input);
        }
      }
      std::cout << "C" << bs << " round " << round << " checked" << std::endl;
      }
      for (int row = 0; row < bs; ++row) runner.end_kv_sequence(row + 1);
      if (multi_round) {
        for (auto& request : requests) cache.release(request, {}, false);
        TORCH_CHECK(cache.available_kv() == cache_config.kv_slots &&
            cache.available_mamba() == cache_config.mamba_slots,
            "allocator leaked reserved KV or recurrent slots after request release");
      }
      std::cout << "C" << bs << " target checked" << std::endl;
    }
    if (target_graphs) {
      auto* graphs = dynamic_cast<CudaGraphRunner*>(runner.decode_graph_runner());
      TORCH_CHECK(graphs && graphs->state().capture_count == 2 &&
          graphs->state().replay_count == 2 * rounds,
          "target fixture bypassed its captured buckets");
    }
    if (with_draft && draft_graphs) {
      auto* graphs = dynamic_cast<CudaGraphRunner*>(block_worker->draft_model_runner().decode_graph_runner());
      TORCH_CHECK(graphs && graphs->state().capture_count == 2 &&
          graphs->state().replay_count == 2 * rounds,
          "draft fixture bypassed its captured buckets");
      TORCH_CHECK(block_worker->draft_sampler()->out.ne(-1).any().item<bool>(),
          "draft graph omitted the selector tail");
    }
    if (with_draft && !draft_graphs)
      TORCH_CHECK(block_worker->draft_sampler()->out.eq(-1).all().item<bool>(),
          "eager decode unexpectedly executed the registered capture sampler");
    auto mapping = runner.request_pool()->req_to_token().clone();
    block_worker.reset();
    ok &= equal(runner.request_pool()->req_to_token(), mapping, "target mapping after draft teardown");
    return ok ? 0 : 1;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
