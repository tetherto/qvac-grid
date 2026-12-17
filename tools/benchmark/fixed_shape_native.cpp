// Controlled-shape execution of the same Qwen3_5Model, piecewise segments and
// MultiDeviceCudaGraph used by serving. Input fixtures are observations from
// the SGLang production runner. No scheduler or serving branch is changed.
#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/utils/json.h"
#include "controlled_sampling_native.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/observability/gpu_timer_span.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>

using qvac_grid::json::Value;
using I = std::int64_t;
using V = std::vector<I>;
namespace {
V ints(const Value& value) {
  V result;
  for (const auto& v : value.array()) result.push_back(v.integer());
  return result;
}
at::Tensor tensor(const V& v, const at::Device& device, at::ScalarType type = at::kLong) {
  return at::tensor(v, at::kLong).to(device, type);
}
void numbers(std::ostream& out, const V& values) {
  out << '[';
  for (std::size_t i=0; i<values.size(); ++i) out << (i ? "," : "") << values[i];
  out << ']';
}
V host(const at::Tensor& value) {
  auto copy = value.to(at::kCPU, at::kLong).contiguous().view({-1});
  return V(copy.data_ptr<I>(), copy.data_ptr<I>() + copy.numel());
}
struct Step {
  bool decode, seed, graph;
  I real, padded, padded_tokens;
  V ids, positions, cache_loc, states, prefix, extend, lengths, expected;
  std::shared_ptr<std::vector<V>> kv;
  std::vector<double> logprobs;
  std::string logits_file;
  explicit Step(const Value& v, std::shared_ptr<std::vector<V>> layout)
      : decode(v.at("decode").boolean()), seed(v.at("seed_prefix").boolean()),
        graph(v.at("graph_eligible").boolean()), real(v.at("real_batch").integer()),
        padded(v.at("padded_batch").integer()), padded_tokens(v.at("padded_tokens").integer()),
        ids(ints(v.at("input_ids"))), positions(ints(v.at("positions"))),
        cache_loc(ints(v.at("out_cache_loc"))), states(ints(v.at("state_slots"))),
        prefix(ints(v.at("prefix_lengths"))), extend(ints(v.at("extend_lengths"))),
        lengths(ints(v.at("sequence_lengths"))), expected(ints(v.at("output_ids"))), kv(std::move(layout)) {
    if (real<=0 || padded<real || static_cast<I>(states.size())!=real ||
        lengths.size()!=states.size() || prefix.size()!=states.size() ||
        extend.size()!=states.size() || expected.size()!=states.size() ||
        std::any_of(extend.begin(),extend.end(),[](I n){return n<=0;}) ||
        std::accumulate(extend.begin(),extend.end(),I{0})!=static_cast<I>(cache_loc.size()))
      throw std::runtime_error("invalid fixture dimensions");
    if (kv->empty()) kv->resize(real);
    if (static_cast<I>(kv->size())!=real) throw std::runtime_error("fixture batch changed");
    I offset=0;
    for (I i=0;i<real;++i) {
      auto& row=kv->at(i);
      if (prefix.at(i)!=static_cast<I>(row.size())) throw std::runtime_error("non-contiguous fixture history");
      row.insert(row.end(),cache_loc.begin()+offset,cache_loc.begin()+offset+extend.at(i));
      offset+=extend[i];
      if (auto full=v.object().find("kv_indices"); full!=v.object().end() && ints(full->second.array().at(i))!=row)
        throw std::runtime_error("recorded KV allocation differs from fixture history");
    }
    for (const auto& lp : v.at("output_logprobs").array()) logprobs.push_back(lp.number());
    if (auto p=v.object().find("logits_file"); p!=v.object().end()) logits_file=p->second.string();
    if (real<=0 || padded<real || static_cast<I>(kv->size())!=real ||
        states.size()!=kv->size() || lengths.size()!=kv->size() || expected.size()!=kv->size() || logprobs.size()!=kv->size())
      throw std::runtime_error("invalid fixture batch shape");
    for (I i=0;i<real;++i) if (lengths[i] != static_cast<I>(kv->at(i).size()) ||
        prefix[i]+extend[i]!=lengths[i]) throw std::runtime_error("fixture KV/sequence lengths differ");
    if (std::accumulate(extend.begin(),extend.end(),I{0})!=static_cast<I>(ids.size()) ||
        cache_loc.size()!=ids.size() || positions.size()!=ids.size())
      throw std::runtime_error("fixture packed input shape differs");
  }
};
struct Batch {
  qvac_grid::Qwen3_5Batch value;
  std::shared_ptr<qvac_grid::TritonPagedAttention> attention;
};
}
int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: " << argv[0] << " MODEL MANIFEST FIXTURE TP OUTPUT_JSONL\n";
    return 2;
  }
  try {
    const auto cold_started=std::chrono::steady_clock::now();
    auto read_json=[](const std::filesystem::path& path) {
      std::ifstream input(path);
      if(!input) throw std::runtime_error("cannot read fixture "+path.string());
      return qvac_grid::json::parse(std::string((std::istreambuf_iterator<char>(input)),{}));
    };
    std::vector<std::pair<std::filesystem::path,std::filesystem::path>> jobs;
    const auto requested=read_json(argv[3]);
    if(requested.is_array()) {
      for(const auto& item:requested.array())
        jobs.emplace_back(item.at("fixture").string(),std::filesystem::path(argv[5])/item.at("output").string());
    }else jobs.emplace_back(argv[3],argv[5]);
    if(jobs.empty()) throw std::runtime_error("empty fixture job list");
    std::set<std::filesystem::path> outputs;
    for(const auto& [_,output]:jobs)
      if(std::filesystem::exists(output)||!outputs.insert(output).second)
        throw std::runtime_error("output exists or is duplicated; refusing to replace evidence");
    const auto fixture=read_json(jobs.front().first);
    std::vector<Step> steps;
    auto layout=std::make_shared<std::vector<V>>();
    for (const auto& v:fixture.at("steps").array()) steps.emplace_back(v,layout);
    if (steps.empty()) throw std::runtime_error("empty execution fixture");
    const int tp=std::stoi(argv[4]);
    if(tp<=0)throw std::runtime_error("tensor parallel size must be positive");
    std::vector<int> devices(tp); std::iota(devices.begin(),devices.end(),0);
    const at::Device device(at::kCUDA,0);
    const c10::cuda::CUDAGuard guard(device);
    const std::filesystem::path manifest(argv[2]);
    auto package=std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest),manifest.parent_path());
    qvac_grid::PackageKernels kernels(package,0);
    qvac_grid::GpuTimerKernel timer_kernel(*package,0);
    qvac_grid::AutotuneTable tuning(kernels.data("tuning"));
    qvac_grid::Qwen3_5Model model(argv[1],package,tuning,qvac_grid::ParallelConfig::local_tensor_parallel(devices));
    // Qwen3_5ExecutableModel releases unused weight-loading allocations
    // before allocating KV and recurrent pools. Follow the same lifecycle;
    // retaining that scratch would inflate device-wide fixed-runner memory.
    c10::cuda::CUDACachingAllocator::emptyCache();
    I kv_slots=1,state_slots=1,max_tokens=1,kv_capacity=1;
    std::set<I,std::greater<I>> prefill_buckets,decode_buckets;
    for (const auto& step:steps) {
      max_tokens=std::max(max_tokens,step.padded_tokens);
      kv_capacity=std::max(kv_capacity,std::accumulate(step.lengths.begin(),step.lengths.end(),I{0})+step.padded);
      for (I slot:step.states) state_slots=std::max(state_slots,slot+1);
      if(step.graph) (step.decode?decode_buckets:prefill_buckets).insert(step.decode?step.padded:step.padded_tokens);
    }
    for (const auto& row:*layout) for (I slot:row) kv_slots=std::max(kv_slots,slot+1);
    if (auto settings=fixture.object().find("pool_settings");settings!=fixture.object().end()) {
      const I desired_kv=settings->second.at("kv_capacity").integer()+1;
      const I desired_states=settings->second.at("recurrent_capacity").integer();
      if (desired_kv<kv_slots || desired_states+1<state_slots) throw std::runtime_error("fixture exceeds recorded pool capacity");
      kv_slots=desired_kv; state_slots=desired_states;
    }
    if(auto settings=fixture.object().find("graph_settings");settings!=fixture.object().end()) {
      for(I bucket:ints(settings->second.at("prefill_buckets"))) prefill_buckets.insert(bucket);
      for(I bucket:ints(settings->second.at("decode_buckets"))) decode_buckets.insert(bucket);
    }
    if(!prefill_buckets.empty()) max_tokens=std::max(max_tokens,*prefill_buckets.begin());
    if(!decode_buckets.empty()) {
      max_tokens=std::max(max_tokens,*decode_buckets.begin());
      kv_capacity=std::max(kv_capacity,kv_slots+*decode_buckets.begin());
    }
    const I collective_tokens=qvac_grid::kFuseAllreduceMaxBatchSize;
    model.configure_collectives(*package,false);
    auto kv_pools=model.allocate_kv_pools(kv_slots,state_slots,kv_slots);
    auto state_pools=model.allocate_state_pools(state_slots);
    const auto& config=model.local_config();
    const auto options=at::TensorOptions().device(device).dtype(at::kLong);
    auto prefill_attention=std::make_shared<qvac_grid::TritonPagedAttention>(kernels,
        config.num_attention_heads,config.num_key_value_heads,config.head_dim);
    auto make_batch=[&](const Step& step, bool stable) {
      Batch result;
      result.attention=step.decode?std::make_shared<qvac_grid::TritonPagedAttention>(kernels,
          config.num_attention_heads,config.num_key_value_heads,config.head_dim):prefill_attention;
      auto& b=result.value;
      b.decode=step.decode;
      b.input_ids=at::zeros({stable?step.padded:static_cast<I>(step.ids.size())},options);
      b.last_token_rows=at::zeros({stable?step.padded:step.real},options);
      b.padded_tokens=step.decode?0:step.padded_tokens;
      b.piecewise_graph=!step.decode && step.graph;
      auto& a=b.attention;
      a.decode=step.decode; a.num_tokens=b.input_ids.numel();
      a.piecewise_graph=b.piecewise_graph;
      a.positions=at::zeros({3,max_tokens},options);
      a.out_cache_loc=at::zeros_like(b.input_ids);
      a.qo_indptr=at::arange((stable?step.padded:step.real)+1,options.dtype(at::kInt));
      a.kv_indptr=a.qo_indptr.clone();
      a.kv_indices=at::zeros({stable?kv_capacity:std::accumulate(step.lengths.begin(),step.lengths.end(),I{0})},options);
      a.kv_last_page_len=at::ones({stable?step.padded:step.real},options.dtype(at::kInt));
      a.triton=result.attention.get();
      b.linear_attention=qvac_grid::GatedDeltaBatch::decode_step(
          at::full({stable?step.padded:step.real},-1,options.dtype(at::kInt)));
      b.linear_attention.alt_stream=c10::cuda::getStreamFromPool(false,0);
      return result;
    };
    auto fill=[&](Batch& target,const Step& step) {
      auto& b=target.value; auto& a=b.attention;
      b.input_ids.zero_(); b.input_ids.narrow(0,0,step.ids.size()).copy_(tensor(step.ids,device));
      a.positions.zero_(); a.positions.narrow(1,0,step.positions.size()).copy_(tensor(step.positions,device).expand({3,static_cast<I>(step.positions.size())}));
      a.out_cache_loc.zero_(); a.out_cache_loc.narrow(0,0,step.cache_loc.size()).copy_(tensor(step.cache_loc,device));
      V qo{0},indptr{0},indices,last;
      for (I i=0;i<step.real;++i) {
        qo.push_back(qo.back()+step.extend[i]);
        const auto& row=step.kv->at(i);
        indices.insert(indices.end(),row.begin(),row.begin()+step.lengths[i]);
        indptr.push_back(indices.size()); last.push_back(qo.back()-1);
      }
      for (I i=step.real;i<(step.decode?step.padded:step.real);++i) {
        qo.push_back(qo.back()+1); indices.push_back(0); indptr.push_back(indices.size()); last.push_back(i);
      }
      a.qo_indptr.copy_(tensor(qo,device,at::kInt));
      a.kv_indptr.copy_(tensor(indptr,device,at::kInt));
      a.kv_indices.zero_(); a.kv_indices.narrow(0,0,indices.size()).copy_(tensor(indices,device,at::kLong));
      b.last_token_rows.copy_(tensor(last,device));
      V slots=step.states; slots.resize(step.decode?step.padded:step.real,-1);
      if (step.decode) b.linear_attention.cache_indices.copy_(tensor(slots,device,at::kInt));
      else {
        b.linear_attention=qvac_grid::GatedDeltaBatch::extend(step.extend,step.prefix,tensor(slots,device,at::kInt));
        b.linear_attention.piecewise_graph=b.piecewise_graph;
      }
      target.attention->plan(a.qo_indptr.cpu(),a.kv_indptr.cpu(),step.decode);
      model.prepare_batch(b);
      // Check the tensors actually given to the model, including layout.
      if (host(b.input_ids.narrow(0,0,step.ids.size()))!=step.ids ||
          host(a.kv_indices.narrow(0,0,indices.size()))!=indices ||
          host(a.out_cache_loc.narrow(0,0,step.cache_loc.size()))!=step.cache_loc)
        throw std::runtime_error("staged model inputs differ from the execution fixture");
    };
    std::map<I,std::unique_ptr<Batch>> decode_inputs;
    std::map<I,std::unique_ptr<qvac_grid::MultiDeviceCudaGraph>> graphs;
    std::map<I,std::uint64_t> collective_nodes;
    // Match the production graph inventory, including buckets not used by
    // this cell. Otherwise startup memory comparisons would be misleading.
    for(I bucket:prefill_buckets) {
      Step dummy=steps.front();
      const I count=std::min(bucket,kv_slots-1);
      dummy.decode=false;dummy.graph=true;dummy.real=1;dummy.padded=1;dummy.padded_tokens=bucket;
      dummy.ids=V(count,0);dummy.positions=V(count);std::iota(dummy.positions.begin(),dummy.positions.end(),0);
      dummy.cache_loc=V(count);std::iota(dummy.cache_loc.begin(),dummy.cache_loc.end(),1);
      dummy.kv=std::make_shared<std::vector<V>>(1,dummy.cache_loc);
      dummy.states={0};dummy.prefix={0};dummy.extend={count};dummy.lengths={count};
      auto b=make_batch(dummy,false);fill(b,dummy);
      (void)model.forward(b.value,kv_pools,state_pools);
      for(int rank:devices) {const c10::cuda::CUDAGuard rank_guard(rank);c10::cuda::getCurrentCUDAStream(rank).synchronize();}
    }
    for (const auto& pool:state_pools) pool->reset_padding_slot();
    // Qwen3_5ExecutableModel::capture_decode_graphs shares a pool and the
    // leader's maximum-size input storage across all buckets. Independent
    // pools here would measure a different memory layout from serving.
    const auto decode_pool=at::cuda::graph_pool_handle();
    std::optional<Batch> maximum_decode_inputs;
    if(!decode_buckets.empty()) {
      Step dummy=steps.back();dummy.decode=true;dummy.graph=true;dummy.padded=*decode_buckets.begin();
      maximum_decode_inputs.emplace(make_batch(dummy,true));
    }
    for (I bucket:decode_buckets) {
      auto b=std::make_unique<Batch>(*maximum_decode_inputs);
      b->attention=std::make_shared<qvac_grid::TritonPagedAttention>(kernels,
          config.num_attention_heads,config.num_key_value_heads,config.head_dim);
      auto& value=b->value;
      value.input_ids=value.input_ids.narrow(0,0,bucket);
      value.last_token_rows=value.last_token_rows.narrow(0,0,bucket);
      value.linear_attention.cache_indices=value.linear_attention.cache_indices.narrow(0,0,bucket);
      value.linear_attention.num_sequences=bucket;
      value.linear_attention.num_tokens=bucket;
      value.attention.num_tokens=bucket;
      value.attention.out_cache_loc=value.attention.out_cache_loc.narrow(0,0,bucket);
      value.attention.qo_indptr=value.attention.qo_indptr.narrow(0,0,bucket+1);
      value.attention.kv_indptr=value.attention.kv_indptr.narrow(0,0,bucket+1);
      value.attention.kv_last_page_len=value.attention.kv_last_page_len.narrow(0,0,bucket);
      value.attention.triton=b->attention.get();
      b->value.last_token_rows.copy_(at::arange(bucket,options));
      b->attention->plan(b->value.attention.qo_indptr.cpu(),b->value.attention.kv_indptr.cpu(),true);
      model.prepare_batch(b->value);
      auto graph=std::make_unique<qvac_grid::MultiDeviceCudaGraph>(devices,decode_pool);
      { const qvac_grid::ModelCaptureMode mode;
        auto collectives=model.collective_graph_capture();
        graph->capture([&]{
          const auto before=model.optimized_allreduce_calls();
          auto result=model.forward(b->value,kv_pools,state_pools);
          collective_nodes[bucket]=model.optimized_allreduce_calls()-before;
          return result;
        },true);
        collectives.finish(); }
      graphs.emplace(bucket,std::move(graph)); decode_inputs.emplace(bucket,std::move(b));
    }
    bool correct=true;
    for(std::size_t job_index=0;job_index<jobs.size();++job_index) {
    const auto& [fixture_path,output_path]=jobs[job_index];
    const auto fixture=read_json(fixture_path);
    const auto& job=fixture.at("job");
    const I warmups=job.at("warmups").integer(),repetitions=job.at("repetitions").integer();
    if(warmups<0||repetitions<=0) throw std::runtime_error("invalid repetition count");
    if(warmups<5||repetitions<30) {
      const auto d=job.object().find("diagnostic_only");
      if(d==job.object().end()||!d->second.boolean()) throw std::runtime_error("insufficient qualification repetitions");
    }
    if(job_index) {
      const auto& capacities=fixture.at("pool_settings");
      if(capacities.at("kv_capacity").integer()+1!=kv_slots ||
         capacities.at("recurrent_capacity").integer()!=state_slots)
        throw std::runtime_error("job capacities differ from the initialized production pools");
      std::set<I,std::greater<I>> prefill,decode;
      for(I n:ints(fixture.at("graph_settings").at("prefill_buckets")))prefill.insert(n);
      for(I n:ints(fixture.at("graph_settings").at("decode_buckets")))decode.insert(n);
      if(prefill!=prefill_buckets||decode!=decode_buckets)
        throw std::runtime_error("job graph inventory differs from initialized production graphs");
    }
    steps.clear();layout=std::make_shared<std::vector<V>>();
    for(const auto& v:fixture.at("steps").array())steps.emplace_back(v,layout);
    if(steps.empty())throw std::runtime_error("empty execution fixture");
    for(const auto& step:steps) {
      for(I n:step.states)if(n<0||n>state_slots)throw std::runtime_error("state index outside initialized pool");
      for(I n:step.cache_loc)if(n<0||n>=kv_slots)throw std::runtime_error("KV index outside initialized pool");
      if(step.padded_tokens>max_tokens)throw std::runtime_error("step exceeds initialized graph/token capacity");
    }
    if(!output_path.parent_path().empty())std::filesystem::create_directories(output_path.parent_path());
    std::ofstream out(output_path);if(!out)throw std::runtime_error("cannot create evidence output");
    out<<std::setprecision(17);
    out << "{\"kind\":\"startup\",\"model_reused\":" << (job_index?"true":"false")
        << ",\"decode_graph_shared_pool\":true,\"decode_graph_shared_leader_inputs\":true"
        << ",\"weight_load_allocator_released\":true"
        << ",\"collective_workspace_tokens\":" << collective_tokens
        << ",\"cold_start_seconds\":" << (job_index?0.0:std::chrono::duration<double>(std::chrono::steady_clock::now()-cold_started).count())
        << ",\"resolved_settings\":{\"tp_size\":" << tp
        << ",\"max_total_tokens\":" << kv_slots-1
        << ",\"max_mamba_cache_size\":" << state_slots
        << ",\"page_size\":1,\"mamba_ssm_dtype\":\"float32\",\"attention_backend\":\"triton\",\"kv_cache_dtype\":"
        << qvac_grid::json::quote_string(model.fp8_kv_cache()?"fp8_e4m3":"bfloat16")
        << ",\"disable_custom_all_reduce\":false,\"decode_graph_buckets\":";
    numbers(out,V(decode_buckets.rbegin(),decode_buckets.rend()));
    out << ",\"prefill_graph_buckets\":";numbers(out,V(prefill_buckets.rbegin(),prefill_buckets.rend()));
    out << "}}\n";out.flush();
    const auto job_started=std::chrono::steady_clock::now();
    for(int rank_device:devices) c10::cuda::CUDACachingAllocator::resetPeakStats(rank_device);
    for (I iteration=-1;iteration<warmups+repetitions;++iteration) {
      const double iteration_started=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
      for (const auto& pool:state_pools) {
        pool->reset_padding_slot();
        for (I slot=1;slot<=state_slots;++slot) pool->clear_slot(slot);
      }
      I index=0;
      for (const auto& step:steps) {
        std::optional<Batch> eager;
        Batch* b=nullptr;
        if (step.decode && step.graph) b=decode_inputs.at(step.padded).get();
        else { eager.emplace(make_batch(step,false)); b=&*eager; }
        fill(*b,step);
        qvac_grid::GpuTimerSpan timer(timer_kernel);
        const auto before=model.piecewise_replays();
        const auto before_collectives=model.optimized_allreduce_calls();
        timer.begin();
        const auto wall_start=std::chrono::steady_clock::now();
        at::Tensor logits;
        if (step.decode && step.graph) { graphs.at(step.padded)->replay(); logits=graphs.at(step.padded)->output(); }
        else logits=model.forward(b->value,kv_pools,state_pools);
        timer.end(); timer.synchronize();
        const double wall_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-wall_start).count();
        logits=logits.narrow(0,0,step.real);
        const auto tokens=host(logits.argmax(-1));
        auto lp=at::log_softmax(logits,-1).gather(1,tensor(step.expected,device).unsqueeze(1)).cpu().contiguous();
        double max_lp_diff=0;
        for (I i=0;i<step.real;++i) {
          const auto value=lp[i].item<double>();
          if (!std::isfinite(value)) throw std::runtime_error("non-finite output logprob");
          max_lp_diff=std::max(max_lp_diff,std::abs(value-step.logprobs[i]));
        }
        const bool pass=tokens==step.expected && max_lp_diff==0;
        correct &= pass;
        out << "{\"iteration\":" << iteration << ",\"step\":" << index++
            << ",\"measured\":" << (iteration>=warmups?"true":"false")
            << ",\"seed_prefix\":" << (step.seed?"true":"false")
            << ",\"event_device\":" << static_cast<int>(device.index())
            << ",\"timing_backend\":\"flashinfer_globaltimer\",\"forward_ms\":" << timer.milliseconds()
            << ",\"wall_seconds\":" << wall_seconds
            << ",\"real_batch\":" << step.real << ",\"padded_batch\":" << (step.decode?b->value.input_ids.numel():step.real)
            << ",\"padded_tokens\":" << (step.decode?b->value.input_ids.numel():b->value.padded_tokens)
            << ",\"piecewise_replays\":" << model.piecewise_replays()-before
            << ",\"configured_collective_backend\":\"" << model.configured_collective_backend() << '"'
            << ",\"optimized_collectives\":" << (step.decode&&step.graph?collective_nodes.at(step.padded):model.optimized_allreduce_calls()-before_collectives)
            << ",\"decode_replayed\":" << (step.decode&&step.graph?"true":"false")
            << ",\"greedy_match\":" << (tokens==step.expected?"true":"false")
            << ",\"max_logprob_difference\":" << max_lp_diff << ",\"output_ids\":";
        numbers(out,tokens);
        if (iteration==-1) {
          out << ",\"kv_indices_dtype\":\"int64\",\"input_ids\":"; numbers(out,host(b->value.input_ids.narrow(0,0,step.ids.size())));
          out << ",\"out_cache_loc\":"; numbers(out,host(b->value.attention.out_cache_loc.narrow(0,0,step.cache_loc.size())));
          out << ",\"positions\":"; numbers(out,host(b->value.attention.positions.select(0,0).narrow(0,0,step.ids.size())));
          out << ",\"state_slots\":"; numbers(out,host(b->value.linear_attention.cache_indices.narrow(0,0,step.real)));
          const auto qo=host(b->value.attention.qo_indptr), ptr=host(b->value.attention.kv_indptr);
          V observed_lengths,observed_extend,observed_prefix;
          for(I row=0;row<step.real;++row) {
            observed_lengths.push_back(ptr[row+1]-ptr[row]);
            observed_extend.push_back(qo[row+1]-qo[row]);
            observed_prefix.push_back(observed_lengths.back()-observed_extend.back());
          }
          out << ",\"sequence_lengths\":"; numbers(out,observed_lengths);
          out << ",\"extend_lengths\":"; numbers(out,observed_extend);
          out << ",\"prefix_lengths\":"; numbers(out,observed_prefix);
        }
        if (iteration==-1 && !step.logits_file.empty()) {
          const auto path=fixture_path.parent_path()/step.logits_file;
          auto reference=at::empty(logits.sizes(),at::TensorOptions().dtype(at::kFloat));
          std::ifstream f(path,std::ios::binary);
          f.read(static_cast<char*>(reference.data_ptr()),reference.nbytes());
          if (!f || f.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("invalid reference logits file");
          const auto difference=(logits.cpu()-reference).abs().max().item<double>();
          correct &= difference==0;
          out << ",\"full_vocabulary_max_logit_difference\":" << difference;
        }
        out << "}\n"; out.flush();
      }
      out << "{\"kind\":\"iteration\",\"iteration\":" << iteration << ",\"started_unix\":"<<iteration_started
          <<",\"finished_unix\":"<<std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count()
          << ",\"peak_allocated_bytes_per_rank\":[";
      for (std::size_t rank=0;rank<devices.size();++rank) {
        const auto stats=c10::cuda::CUDACachingAllocator::getDeviceStats(devices[rank]);
        out << (rank?",":"") << stats.allocated_bytes[0].peak;
      }
      out << "],\"peak_reserved_bytes_per_rank\":[";
      for (std::size_t rank=0;rank<devices.size();++rank) {
        const auto stats=c10::cuda::CUDACachingAllocator::getDeviceStats(devices[rank]);
        out << (rank?",":"") << stats.reserved_bytes[0].peak;
      }
      out << ']';
      if(iteration==-1) out << ",\"model_reused\":" << (job_index?"true":"false")
          << ",\"cold_start_seconds\":" << (job_index?0.0:std::chrono::duration<double>(std::chrono::steady_clock::now()-cold_started).count())
          << ",\"job_setup_seconds\":" << std::chrono::duration<double>(std::chrono::steady_clock::now()-job_started).count();
      out << "}\n"; out.flush();
    }
    if(job.object().contains("sampling_validation"))
      validate_controlled_sampling(kernels,fixture_path.parent_path()/"sampling-fixture.json",
          output_path.parent_path()/(output_path.stem().string()+"-sampling.json"));
    std::ofstream done(output_path.string()+".done");done<<"completed\n";
    }
    return correct?0:3;
  } catch(const std::exception& e) { std::cerr << "fixed_shape_native: " << e.what() << '\n'; return 1; }
}
