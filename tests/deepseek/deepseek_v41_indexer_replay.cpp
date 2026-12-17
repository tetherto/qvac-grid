#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_indexer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_index_selection.h"
#include <limits>
#include <fstream>
#include <sstream>
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
 if(argc!=4 && argc!=5) return 77;
 try {
  auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
  PackageKernels kernels(package,0); TorchCheckpoint fixture(argv[1]);
  std::ifstream file(std::filesystem::path(argv[1])/"config.json"); std::ostringstream text; text<<file.rdbuf();
  auto config=json::parse(text.str());
  DeepseekV41Parameters params(config,{0,1},at::Device(at::kCUDA,0),&kernels);
  for(const auto& [name,param]:params.bindings().parameters) if(fixture.contains(name)) param->data.copy_(fixture.view(name));
  params.linear("model.layers.0.self_attn.indexer.wq_b").process_weights_after_loading();
  DeepseekV41Indexer indexer(params,config,kernels,0);
  auto get=[&](const std::string& n){return fixture.view(n).cuda();};
  auto queries = [&](const at::Tensor& input, const at::Tensor& freqs) {
    auto projected = indexer.queries(input, freqs);
    return deepseek_v41_rope_fake_quant(kernels, projected, freqs, config.at("qk_rope_head_dim").integer());
  };
  if(argc==5) {
   std::ifstream cases(std::filesystem::path(argv[1])/"cases.txt");
   std::string key;int checked=0,failed=0;
   while(cases>>key) {
    key+='.';
    auto compare=[&](const std::string& name,const at::Tensor& value) {
     auto actual=value.cpu(),expected=fixture.view(key+name);
     bool exact=at::equal(actual.contiguous().view(at::kByte),expected.contiguous().view(at::kByte));
     std::cout<<key<<name<<" exact="<<exact<<" max_abs="
              <<(actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>()<<'\n';
     ++checked;failed+=!exact;
    };
    compare("queries",queries(get(key+"q_input"),get(key+"q_freqs")));
    compare("head_weights",indexer.head_weights(get(key+"weight_input")));
    if(fixture.contains(key+"k_input"))
     compare("index_keys",indexer.index_keys(get(key+"k_input"),get(key+"k_freqs")));
   }
   return checked && !failed ? 0 : 1;
  }
  DeepseekV41Indexer fused(params,config,kernels,0,true);
  int checks=0;
  for(auto rows:{1,7,32,33,129}) {
   const auto p=std::to_string(rows)+".";
   auto f=get(p+"freqs"),x=get(p+"input");
   auto q = queries(get(p+"q_lora"), f);
   auto k = indexer.index_keys(get(p+"latent"),f);
   auto w=indexer.head_weights(x);
   for(const auto& [name,value]:std::vector<std::pair<std::string,at::Tensor>>{
      {"q",q},{"k",k},{"weights",w},{"weights_raw",indexer.head_weights_raw(x)},
      {"scores",indexer.scores(q,k,w)}, {"scores",fused.scores(q,k,w)},
      {"compressed",deepseek_v41_rope_fake_quant(kernels,get(p+"latent"),f,64,true)},
      {"cand_scores",indexer.candidate_scores(q,get(p+"cand_k"),w,get(p+"cand_blocks"),get(p+"cand_lens"),8)}}) {
    if(!at::equal(value.cpu().contiguous().view(at::kByte),fixture.view(p+name).contiguous().view(at::kByte)))
      throw std::runtime_error("indexer mismatch "+p+name);
    ++checks;
   }
  }
  if(fixture.contains("capture.q")) {
    auto q = get("capture.q"), k = get("capture.k"), w = get("capture.w");
    auto lengths = get("capture.lens"), blocks = get("capture.blocks");
    auto reference = get("capture.scores"), ref_columns = get("capture.columns");
    auto compact = indexer.scores(q, k, w, true);
    auto columns = indexer.candidate_scores(q, k, w, blocks, lengths, 8, true);
    auto exact = [&](const at::Tensor& got, const at::Tensor& want) {
      if (!at::equal(got.contiguous().view(at::kByte), want.contiguous().view(at::kByte)))
        throw std::runtime_error("captured BF16 prefill selection mismatch");
      ++checks;
    };
    exact(compact.to(at::kFloat), reference);
    for (auto width : {std::int64_t{513}, k.size(0)}) {
      auto keys = k.narrow(0, 0, width);
      for (auto rows : {std::int64_t{1}, std::int64_t{7}, q.size(0)}) {
        auto queries = q.narrow(0, 0, rows), weights = w.narrow(0, 0, rows);
        auto want = reference.narrow(0, 0, rows).narrow(1, 0, width);
        exact(fused.scores(queries, keys, weights), want);
        exact(fused.scores(queries, keys, weights, true), want.to(at::kBFloat16));
      }
    }
    exact(columns.to(at::kFloat), ref_columns);
    for (auto width : {std::int64_t{513}, std::int64_t{2049}, k.size(0)}) {
      if (width > k.size(0)) continue;
      auto slots = at::arange(width, lengths.options().dtype(at::kLong)).flip({0});
      auto visible = (lengths - (k.size(0) - width)).clamp_min(0);
      auto past = at::arange(width, lengths.options()).unsqueeze(0) >= visible.unsqueeze(1);
      for (auto rows : {std::int64_t{1}, q.size(0)}) {
        auto lens = visible.narrow(0, 0, rows);
        auto masked = [&](const at::Tensor& s) {
          return s.narrow(0, 0, rows).narrow(1, 0, width).masked_fill(
              past.narrow(0, 0, rows), -std::numeric_limits<float>::infinity());
        };
        auto score = masked(compact), ref = masked(reference);
        auto candidates = deepseek_v41_candidate_blocks(score, lens, 2048, 8);
        auto ref_candidates = deepseek_v41_candidate_blocks(ref, lens, 2048, 8);
        exact(candidates, ref_candidates);
        for (bool consume : {false, true}) {
          auto actual = deepseek_v41_select_indices(score, lens, slots, 512, consume ? candidates : at::Tensor{});
          auto expected = deepseek_v41_select_indices(ref, lens, slots, 512, consume ? ref_candidates : at::Tensor{});
          exact(actual.positions, expected.positions);
          exact(actual.slots, expected.slots);
        }
        if (width == k.size(0)) {
          auto select = [&](const at::Tensor& c) {
            return deepseek_v41_select_candidate_columns(c.narrow(0, 0, rows), lens, slots, 512,
                width, blocks.narrow(0, 0, rows), 8);
          };
          auto actual = select(columns), expected = select(ref_columns);
          exact(actual.positions, expected.positions);
          exact(actual.slots, expected.slots);
        }
      }
    }
  }
  std::cout<<checks<<" byte-exact upstream V4.1 indexer outputs\n";
 } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
