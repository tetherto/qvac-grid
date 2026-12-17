#include "qvac_grid/models/deepseek_v41/deepseek_v41_engram.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_loader.h"
#include <iostream>
#include <fstream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if (argc!=4 && argc!=5 && argc!=6) return 77;
  try {
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    PackageKernels kernels(package,0);
    TorchCheckpoint fixture(argv[1]);
    if(argc>=5) {
      std::ifstream metadata(std::filesystem::path(argv[1])/"epsilon.txt");double eps;metadata>>eps;
      if(!metadata)throw std::runtime_error("invalid Engram fixture epsilon");
      const auto get=[&](const std::string& n){return fixture.view(n).cuda();};
      auto qw=get("qw"),kw=get("kw");
      std::ifstream cases(std::filesystem::path(argv[1])/"cases.txt");std::string key;
      int checked=0,failed=0;
      while(cases>>key) {
        key+='.';
        auto actual=(argc==6 ? deepseek_v41_engram_gate(kernels,get(key+"x"),get(key+"kv"),qw,kw,
            eps,1e-6,get(key+"input_ids"),129264) :
            deepseek_v41_engram_gate(kernels,get(key+"x"),get(key+"kv"),qw,kw,eps)).cpu();
        auto expected=fixture.view(key+"out");
        const bool exact=at::equal(actual.contiguous().view(at::kByte),expected.contiguous().view(at::kByte));
        std::cout<<key<<"gate exact="<<exact<<" max_abs="
                 <<(actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>()<<'\n';
        ++checked;failed+=!exact;
      }
      return checked && !failed ? 0 : 1;
    }
    auto layout=DeepseekV41EngramLayout::build(1,2,1,11);
    DeepseekV41EngramTable table(layout,0,11,256,0,1,at::Device(at::kCUDA,0),EngramConfig{"cpu","none","all_reduce"},nullptr);
    table.weight.copy_(fixture.view("weight")); table.scale.copy_(fixture.view("scale"));
    const auto ids=fixture.view("ids").cuda();
    int checked=0;
    for (bool host : {false,true}) for (bool sort : {false,true}) {
      auto output=deepseek_v41_engram_gather(kernels,host ? table.weight : table.weight.cuda(),
          host ? table.scale : table.scale.cuda(),ids,0,sort);
      if (!at::equal(output.cpu().view(at::kByte),fixture.view("gather").view(at::kByte)))
        throw std::runtime_error("Engram gather mismatch");
      ++checked;
    }
    for (const auto key : {"small","model"}) {
      auto output=deepseek_v41_engram_gate(kernels,fixture.view(std::string(key)+".x").cuda(),
          fixture.view(std::string(key)+".kv").cuda(),fixture.view(std::string(key)+".qw").cuda(),
          fixture.view(std::string(key)+".kw").cuda(),1e-20);
      if (!at::equal(output.cpu().view(at::kByte),fixture.view(std::string(key)+".out").view(at::kByte)))
        throw std::runtime_error("Engram gate mismatch");
      ++checked;
    }
    const auto gpu=[&](const std::string& name) { return fixture.view(name).cuda(); };
    DeepseekV41EngramHistory history(kernels,gpu("hash.token_map"),gpu("hash.multipliers"),
        gpu("hash.primes"),gpu("hash.offsets"),2,3);
    history.restore(0,{1,2,3}); history.restore(1,{8,9});
    auto extend=history.extend(gpu("extend.ids"),gpu("extend.positions"),gpu("extend.slots"),
        gpu("extend.starts"),gpu("extend.lengths"),gpu("extend.loc"),6);
    if (!at::equal(extend.cpu(),fixture.view("extend.out")) ||
        !at::equal(history.history().cpu(),fixture.view("extend.history")))
      throw std::runtime_error("Engram extend hash/history mismatch");
    ++checked;
    auto decode=history.decode(gpu("decode.ids"),gpu("decode.positions"),gpu("extend.slots"),gpu("decode.loc"));
    if (!at::equal(decode.cpu(),fixture.view("decode.out")) ||
        !at::equal(history.history().cpu(),fixture.view("decode.history")))
      throw std::runtime_error("Engram decode hash/history mismatch");
    ++checked;
    history.release(0); history.restore(1,{1,2,3,4,5});
    auto rows=history.history().cpu();
    if (rows[0].count_nonzero().item<int>() ||
        !at::equal(rows[1],at::tensor({3,4,5},at::kInt)))
      throw std::runtime_error("Engram slot reuse/retained-prefix restoration mismatch");
    ++checked;
    // Reuse one slot while previous transfers and reads are still queued.
    constexpr int rounds = 32;
    std::vector<at::Tensor> snapshots;
    std::vector<std::int32_t> expected;
    for (int id = 1; id <= rounds; ++id) {
      history.restore(0, {id});
      snapshots.push_back(history.history()[0].clone());
      history.release(0);
      snapshots.push_back(history.history()[0].clone());
      expected.insert(expected.end(), {0, 0, id, 0, 0, 0});
    }
    if (!at::equal(at::stack(snapshots).cpu(), at::tensor(expected, at::kInt).view({rounds * 2, 3})))
      throw std::runtime_error("Engram queued slot restoration and release mismatch");
    ++checked;
    std::cout << checked << " byte-identical Engram lookup/gate cases\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
