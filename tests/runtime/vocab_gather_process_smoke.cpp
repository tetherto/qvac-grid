#include "qvac_grid/distributed/vocab_gather.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/distributed/symm_workspace.h"
#include "qvac_grid/distributed/symmetric_memory.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>
extern char** environ;
namespace {
using namespace qvac_grid;
bool same(const at::Tensor& a,const at::Tensor& b){return a.sizes()==b.sizes() && at::equal(a.contiguous().cpu().view(at::kByte),b.contiguous().cpu().view(at::kByte));}
int run_child(int world,const std::string& manifest,const std::string& artifacts,const std::string& width_arg) {
  const auto width=std::stoll(width_arg);const int rank=std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
  c10::cuda::CUDAGuard guard(rank);auto group=std::make_shared<NcclGroup>(std::vector<int>{rank});
  auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),artifacts);PackageKernels kernels(package,rank);
  dispatch_custom_allreduce(*group,*package,kernels,collective_group_devices(*group),false,"vocab gather component");
  if(!group->custom_all_reduce())throw std::runtime_error("this component requires the custom all-reduce selected upstream");
  auto* comm=group->custom_all_reduce();const auto pull_rows=comm->max_push_size()/(width*4)+1;
  std::optional<WorkspaceLease> first_lease;
  if (comm->uses_shared_workspace()) {
    first_lease = comm->request_workspace("identity_check", true);
    auto same_lease = comm->request_workspace("same_group", false);
    if (first_lease->workspace != same_lease.workspace || first_lease->workspace->finalized())
      throw std::runtime_error("group requests must share unfinalized storage");
  }
  const auto capacity=std::max<std::int64_t>(16,pull_rows);auto gather=make_vocab_gather(group,kernels,width,at::kFloat,true,capacity);
  if(gather->uses_nvlink()!=comm->has_multicast())throw std::runtime_error("vocabulary gather multicast selection mismatch");
  auto input=[&](std::int64_t rows,std::int64_t cols,int iteration){return (at::arange(rows*cols,at::TensorOptions().device(at::kCUDA,rank).dtype(at::kFloat)).remainder(10000)+rank*100000+iteration).view({rows,cols});};
  int checks=0;
  auto check=[&](const at::Tensor& a,const at::Tensor& b){if(!same(a,b))throw std::runtime_error("NVLink/NCCL byte mismatch");++checks;};
  {auto x=input(1,width,1);auto local=make_vocab_gather(nullptr,kernels,width,at::kFloat,true,16);
   auto nccl=make_vocab_gather(group,kernels,width,at::kFloat,false,16);if(nccl->uses_nvlink())throw std::runtime_error("prefer_nvlink=false ignored");
   check((*local)(x),x);check((*nccl)(x),group->all_gather(x));group->barrier();}
  for(auto rows:std::vector<std::int64_t>{1,3,4,8,16,pull_rows,capacity+1}) {
    auto x=input(rows,width,1);auto expected=group->all_gather(x).clone();
    check((*gather)(x),expected);group->barrier();
    // Captured push/pull/fallback must read changed contents and preserve the
    // first output across the next collective (one-row pull cannot alias).
    auto staged=x.clone();(void)(*gather)(staged);group->barrier();
    auto reduce_input = at::full({rows,32}, rank + 1, x.options().dtype(at::kBFloat16));
    std::vector<at::Tensor> reduced{reduce_input};group->all_reduce_sum(reduced);group->barrier();
    at::cuda::CUDAGraph graph;at::Tensor output;
    auto capture = group->graph_capture();
    {c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,rank));graph.capture_begin();
     reduced={reduce_input};group->all_reduce_sum(reduced);output=(*gather)(staged);graph.capture_end();}
    capture.finish();
    for(int iteration=2;iteration<5;++iteration){
      staged.copy_(input(rows,width,iteration));reduce_input.fill_(rank+iteration);graph.replay();
      auto saved=output.clone();check(saved,group->all_gather(staged));
      check(reduced.front(),at::full_like(reduced.front(),world*(world-1)/2+world*iteration));group->barrier();
    }
    auto first=(*gather)(x);auto preserved=first.clone();(void)(*gather)(input(rows,width,9));check(first,preserved);group->barrier();
  }
  for(auto rows:{1,8}) {
    auto x=input(rows,32,1);auto expected=group->all_gather(x).view({rows,world,32}).transpose(0,1).contiguous().view({world*rows,32});
    check(gather->gather_stacked(x),expected);group->barrier();
  }
  if (first_lease) {
    auto registry = group->symmetric_workspaces();
    if (registry->size()!=1)throw std::runtime_error("AR and vocab allocated separate fitting workspaces");
    auto fit = registry->request({"late_fit",1,0,0});
    if (fit.workspace!=first_lease->workspace)throw std::runtime_error("late fitting request did not reuse workspace");
    auto large = registry->request({"late_growth",first_lease->workspace->capacity().push_slot_bytes+1024,0,0});
    if (large.workspace==first_lease->workspace || registry->size()!=2)
      throw std::runtime_error("late growth must create a distinct workspace");
    registry->finalize();
    auto other_group = std::make_shared<SymmetricMemoryGroup>(*group);
    if (other_group->name()==group->symmetric_memory()->name())throw std::runtime_error("group identity collision");
    SymmetricWorkspaceRegistry other(other_group,[&](const auto& bytes){return group->all_gather_bytes(bytes);});
    auto other_lease=other.request({"isolated_group",1,0,0});
    if(other_lease.workspace==fit.workspace)throw std::runtime_error("workspace escaped its group");
    other.finalize();other.close();
    SymmetricWorkspaceRegistry mismatch(other_group,[&](const auto& bytes){return group->all_gather_bytes(bytes);});
    (void)mismatch.request({"rank_"+std::to_string(rank),1,0,0});
    bool rejected=false;
    try { mismatch.finalize(); } catch(const std::runtime_error& e) {
      rejected=std::string(e.what()).find("requests differ across ranks")!=std::string::npos;
    }
    if(!rejected)throw std::runtime_error("rank request mismatch was not rejected");
    mismatch.close();
  }
  c10::cuda::getCurrentCUDAStream(rank).synchronize();group->barrier();group->shutdown();group->shutdown();gather.reset();
  if(first_lease) {
    bool rejected=false;
    try { (void)first_lease->workspace->capacity(); } catch(const std::logic_error&) {rejected=true;}
    if(!rejected)throw std::runtime_error("lease survived group shutdown as usable storage");
  }
  std::cout<<"rank="<<rank<<" exact="<<checks<<" push/pull/stacked/changed-input graph/alias/fallback passed\n";return 0;
}
std::string encode(const ncclUniqueId& id) {
  static const char* digits = "0123456789abcdef";
  std::string result;
  const auto* bytes = reinterpret_cast<const unsigned char*>(&id);
  for (std::size_t index = 0; index < sizeof(id); ++index) {
    result += digits[bytes[index] >> 4];
    result += digits[bytes[index] & 15];
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 4 || argc > 5)
      throw std::invalid_argument(
          "usage: vocab_gather_process_smoke WORLD MANIFEST ARTIFACT_DIR [FIXTURE]");
    const int world = std::stoi(argv[1]);
    const std::string fixture = argc == 5 ? argv[4] : "";
    if (std::getenv("QVAC_GRID_TP_RANK"))
      return run_child(world, argv[2], argv[3], fixture);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < world) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: needs " << world << " GPUs\n";
      return 77;
    }
    ncclUniqueId id;
    if (ncclGetUniqueId(&id) != ncclSuccess) throw std::runtime_error("ncclGetUniqueId");
    const std::string encoded = encode(id);
    std::vector<pid_t> children;
    for (int rank = 0; rank < world; ++rank) {
      std::vector<std::string> env_strings;
      for (char** entry = environ; *entry; ++entry) env_strings.emplace_back(*entry);
      env_strings.push_back("QVAC_GRID_TP_RANK=" + std::to_string(rank));
      env_strings.push_back("QVAC_GRID_TP_WORLD_SIZE=" + std::to_string(world));
      env_strings.push_back("QVAC_GRID_NCCL_UNIQUE_ID=" + encoded);
      std::vector<char*> envp;
      for (auto& entry : env_strings) envp.push_back(entry.data());
      envp.push_back(nullptr);
      std::vector<char*> child_argv(argv, argv + argc);
      child_argv.push_back(nullptr);
      pid_t pid = -1;
      if (posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, child_argv.data(),
                      envp.data()) != 0)
        throw std::runtime_error("posix_spawn failed");
      children.push_back(pid);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(15);
    int result = 0;
    std::size_t remaining = children.size();
    while (remaining > 0) {
      for (pid_t& pid : children) {
        if (pid < 0) continue;
        int status = 0;
        const pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == 0) continue;
        if (done < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
          std::cerr << "rank process " << pid << " failed\n";
          result = 1;
          for (pid_t other : children)
            if (other > 0 && other != pid) kill(other, SIGKILL);
        }
        pid = -1;
        --remaining;
      }
      if (result != 0) break;
      if (std::chrono::steady_clock::now() > deadline) {
        for (pid_t pid : children)
          if (pid > 0) kill(pid, SIGKILL);
        throw std::runtime_error("rank processes timed out");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    for (pid_t pid : children)
      if (pid > 0) waitpid(pid, nullptr, 0);
    std::cout << (result == 0 ? "vocab_gather_process_smoke: passed" : "vocab_gather_process_smoke: FAILED")
              << " (world " << world << ")\n";
    return result;
  } catch (const std::exception& error) {
    std::cerr << "vocab_gather_process_smoke: " << error.what() << '\n';
    return 1;
  }
}
