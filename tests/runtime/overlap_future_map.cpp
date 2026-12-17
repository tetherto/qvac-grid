#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/utils/host_tensor.h"
#include <c10/cuda/CUDAFunctions.h>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void array(const std::vector<std::int64_t>& values) {
  std::cout<<'[';
  for (std::size_t i=0;i<values.size();++i) std::cout<<(i?",":"")<<values[i];
  std::cout<<']';
}
}
int main(int argc,char** argv) {
  const bool cuda=argc>1 && std::string(argv[1])=="--cuda";
  if (cuda && !c10::cuda::device_count()) return 77;
  try {
    const at::Device device(cuda?at::kCUDA:at::kCPU, cuda?0:-1);
    constexpr std::int64_t size=33;
    FutureMap future(device,size);
    std::vector<std::int64_t> expected(size,-1),slots(size-1);
    std::iota(slots.begin(),slots.end(),1);
    std::mt19937 rng(1919);
    std::cout<<"{\"cases\":[";
    for (int step=0;step<300;++step) {
      std::shuffle(slots.begin(),slots.end(),rng);
      auto rows=slots;
      rows.resize(1+rng()%(size-1));
      std::vector<std::int64_t> seeds,inputs,outputs;
      for (auto row:rows) {
        const auto seed=(expected[row]<0 || rng()%4==0)?std::int64_t(rng()%50000):-1;
        seeds.push_back(seed);if (seed>=0)expected[row]=seed;
        inputs.push_back(expected[row]);outputs.push_back(rng()%50000);
      }
      ForwardBatch batch;
      batch.device=device;batch.req_pool_indices_cpu=rows;
      batch.req_pool_indices=host_tensor(rows,at::kLong,device);
      resolve_forward_inputs(batch,future,seeds);
      if (!at::equal(batch.input_ids.cpu(),at::tensor(inputs,at::kLong)))
        throw std::runtime_error("FutureMap resolved wrong request tokens");
      auto retained=batch.input_ids;
      auto published=host_tensor(outputs,at::kLong,device);
      future.stash_bonus_tokens(batch.req_pool_indices,published);
      // Graph output reuse and next publication must not overwrite resolved
      // inputs retained by the in-flight previous batch.
      published.zero_();
      if (!at::equal(retained.cpu(),at::tensor(inputs,at::kLong)))
        throw std::runtime_error("publication overwrote an in-flight input");
      for (std::size_t i=0;i<rows.size();++i) expected[rows[i]]=outputs[i];
      std::cout<<(step?",":"")<<"{\"slots\":";array(rows);
      std::cout<<",\"seeds\":";array(seeds);
      std::cout<<",\"resolved\":";array(inputs);
      std::cout<<",\"published\":";array(outputs);std::cout<<'}';
    }
    int rejected=0;
    for (const auto& seeds:std::vector<std::vector<std::int64_t>>{{-2},{1,2},{}}) {
      ForwardBatch batch;batch.device=device;batch.req_pool_indices_cpu={1};
      batch.req_pool_indices=host_tensor(batch.req_pool_indices_cpu,at::kLong,device);
      try {resolve_forward_inputs(batch,future,seeds);}
      catch(const std::invalid_argument&) {++rejected;}
    }
    if (rejected!=3) throw std::runtime_error("invalid relay seeds were accepted");
    std::cout<<"],\"refusals\":"<<rejected<<"}\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
