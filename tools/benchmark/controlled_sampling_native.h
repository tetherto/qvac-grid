#pragma once
// Sample frozen production-runner logits through the normal native sampler.
#include "qvac_grid/utils/json.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <map>


inline void validate_controlled_sampling(qvac_grid::PackageKernels& kernels,
    const std::filesystem::path& fixture_path,const std::filesystem::path& output_path) {
    if(std::filesystem::exists(output_path)) throw std::runtime_error("refusing to replace evidence");
    std::ifstream input(fixture_path);std::string text((std::istreambuf_iterator<char>(input)),{});
    auto fixture=qvac_grid::json::parse(text);
    auto batch=fixture.at("batch").integer(),vocab=fixture.at("vocab").integer(),draws=fixture.at("draws").integer();
    if(batch<=0||vocab<=0||draws<=0) throw std::runtime_error("invalid sampling dimensions");
    const at::Device device(at::kCUDA,0);const c10::cuda::CUDAGuard guard(device);
    auto host=at::empty({batch,vocab},at::TensorOptions().dtype(at::kFloat));
    std::ifstream file(std::filesystem::path(fixture_path).parent_path()/fixture.at("logits_file").string(),std::ios::binary);
    file.read(static_cast<char*>(host.data_ptr()),host.nbytes());
    if(!file||file.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("invalid logits file size");
    auto base=host.to(device);
    if(!at::isfinite(base).all().item<bool>()) throw std::runtime_error("non-finite reference logits");
    std::ofstream out(output_path);out<<"{\"cases\":[";bool first=true;
    for(const auto& test:fixture.at("cases").array()) {
      const auto& p=test.at("parameters");
      qvac_grid::ResolvedSamplingParameters params;
      params.temperature=p.at("temperature").number();params.top_k=p.at("top_k").integer();
      params.top_p=p.at("top_p").number();params.min_p=p.at("min_p").number();
      params.repetition_penalty=p.at("repetition_penalty").number();
      params.frequency_penalty=p.at("frequency_penalty").number();params.presence_penalty=p.at("presence_penalty").number();
      params.return_logprobs=true;params.validate();
      std::vector<std::vector<std::uint32_t>> histories;
      for(const auto& row:test.at("penalty_history").array()) {
        histories.emplace_back();
        for(const auto& token:row.array()) {
          auto id=token.integer();if(id<0||id>=vocab)throw std::runtime_error("history token outside vocabulary");
          histories.back().push_back(id);
        }
      }
      if(histories.size()!=static_cast<std::size_t>(batch))throw std::runtime_error("penalty history batch differs");
      // Each row's history goes to the penalizers one token per step, as decode feeds them.
      qvac_grid::BatchedPenalizerOrchestrator penalizers(vocab,device);
      std::vector<qvac_grid::SamplingRow> rows;
      for(auto& history:histories) {
        const auto row=penalizers.prepare(params,{});
        for(auto token:history) {
          const std::int64_t r=row,t=token;penalizers.cumulate_output_tokens({&r,1},{&t,1});
        }
        rows.push_back({&params,row});
      }
      const qvac_grid::SamplingBatchInfo info(rows,vocab,device,&penalizers,false);
      qvac_grid::Sampler sampler(kernels,device,fixture.at("seed").integer(),
                                 qvac_grid::SamplingBackend::kFlashInfer);
      std::map<std::uint32_t,std::uint64_t> histogram;
      std::vector<std::map<std::uint32_t,std::uint64_t>> per_row(batch);bool finite=true;
      for(std::int64_t i=0;i<draws;++i) {
        auto logits=base.clone();
        auto sampled=sampler.sample(logits,info);
        if(sampled.size()!=static_cast<std::size_t>(batch))throw std::runtime_error("sampling batch differs");
        for(std::size_t row=0;row<sampled.size();++row) {
          const auto& token=sampled[row];
          ++histogram[token.token_id];++per_row[row][token.token_id];
          finite&=token.logprob.has_value()&&std::isfinite(*token.logprob);
        }
      }
      out<<(first?"":",")<<"{\"name\":"<<qvac_grid::json::quote_string(test.at("name").string())
        <<",\"draws_per_row\":"<<draws<<",\"sampled_logprobs_finite\":"<<(finite?"true":"false")<<",\"histogram\":{";
      bool first_token=true;for(auto [token,count]:histogram) {out<<(first_token?"":",")<<'"'<<token<<"\":"<<count;first_token=false;}
      out<<"},\"histograms_per_row\":[";
      for(std::size_t row=0;row<per_row.size();++row) {
        out<<(row?",":"")<<'{';first_token=true;
        for(auto [token,count]:per_row[row]) {out<<(first_token?"":",")<<'"'<<token<<"\":"<<count;first_token=false;}
        out<<'}';
      }
      out<<"]}";out.flush();first=false;
    }
    out<<"]}\n";
}
