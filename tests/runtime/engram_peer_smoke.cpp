#include "qvac_grid/layers/engram.h"
#include "qvac_grid/distributed/nccl_group.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <sys/wait.h>
#include <unistd.h>
#include <iostream>
#include <cstdlib>

using namespace qvac_grid;
int main(int argc,char** argv) {
  const char* path=std::getenv("QVAC_GRID_TEST_DEEPSEEK_PACKAGE");
  if(!path || !std::filesystem::is_regular_file(std::filesystem::path(path)/"manifest.json"))return 77;
  try {
    if(argc==1) {
      int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess || count<2)return 77;
      ncclUniqueId id{};if(ncclGetUniqueId(&id)!=ncclSuccess)throw std::runtime_error("ncclGetUniqueId");
      const char hex[]="0123456789abcdef";std::string encoded;
      for(unsigned char b:std::string_view(reinterpret_cast<const char*>(&id),sizeof(id))){encoded+=hex[b>>4];encoded+=hex[b&15];}
      setenv("QVAC_GRID_NCCL_UNIQUE_ID",encoded.c_str(),1);setenv("QVAC_GRID_TP_WORLD_SIZE","2",1);
      pid_t children[2];
      for(int rank=0;rank<2;++rank) {
        children[rank]=fork();
        if(children[rank]<0)throw std::runtime_error("fork");
        if(children[rank]==0){const auto r=std::to_string(rank);setenv("QVAC_GRID_TP_RANK",r.c_str(),1);execl(argv[0],argv[0],"rank",nullptr);_exit(1);}
      }
      bool ok=true;for(auto pid:children){int status=0;waitpid(pid,&status,0);ok&=WIFEXITED(status)&&WEXITSTATUS(status)==0;}
      return ok?0:1;
    }
    const int rank=std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
    c10::cuda::CUDAGuard guard(rank);
    NcclGroup group({rank});
    const auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(std::filesystem::path(path)/"manifest.json"),path);
    PackageKernels kernels(package,rank);
    const auto device=at::Device(at::kCUDA,rank);
    const auto options=at::TensorOptions().device(device);
    auto stream=c10::cuda::getStreamFromPool(false,rank);c10::cuda::CUDAStreamGuard stream_guard(stream);
    // Unequal row counts exercise metadata exchange and both sides of the
    // shard boundary; the expected rows are independent of rank placement.
    EngramEmbedding embedding(rank?5:0,rank?8:5,256,device,EngramConfig{"gpu","none","peer_read"},&group);
    auto full=(at::arange(13*256,options.dtype(at::kLong))%23-11).view({13,256}).to(at::kFloat8_e4m3fn);
    embedding.weight.copy_(full.narrow(0,rank?5:0,rank?8:5));
    embedding.scale.view(at::kByte).fill_(127);embedding.finish_load();
    auto ids=at::tensor(std::vector<std::int64_t>{0,4,5,12,3,5,0,12,4,5},at::TensorOptions().dtype(at::kLong)).to(device).view({2,5});
    const auto expected=full.to(at::kBFloat16).index_select(0,ids.reshape({-1})).view({2,5,256});
    const auto reduce=[](at::Tensor&){throw std::runtime_error("peer_read must not all-reduce");};
    const auto compare=[&](const at::Tensor& out){if(!at::equal(out.cpu().view(at::kByte),expected.cpu().view(at::kByte)))throw std::runtime_error("Engram peer rows differ");};
    compare(embedding.forward(kernels,ids,reduce));
    at::cuda::CUDAGraph graph;at::Tensor captured;
    stream.synchronize();group.barrier();
    graph.capture_begin();captured=embedding.forward(kernels,ids,reduce);graph.capture_end();
    graph.replay();compare(captured);stream.synchronize();group.barrier();
    // Both nibbles and the scale vary across the shard boundary. The gather
    // returns the logical embedding width for packed host and peer tables.
    for (const bool host : {false,true}) {
      EngramConfig config=host ? EngramConfig{"cpu","none","all_reduce"}
                               : EngramConfig{"gpu","none","peer_read"};
      EngramEmbedding packed(rank?5:0,rank?8:5,256,device,config,&group,true);
      packed.weight.fill_(rank ? 0xb2 : 0x41);
      packed.scale.view(at::kByte).fill_(rank ? 128 : 127);
      packed.finish_load();
      auto rows=packed.forward(kernels,ids,[&](at::Tensor& data){group.inplace_all_reduce(data);});
      auto reference=at::empty({2,5,256},at::TensorOptions().dtype(at::kFloat));
      const auto host_ids=ids.cpu();
      for (int i=0;i<host_ids.numel();++i) {
        const bool second=host_ids.data_ptr<std::int64_t>()[i]>=5;
        auto row=reference.view({-1,256})[i];
        row.slice(0,0,256,2).fill_(second ? 2.0 : 0.5);
        row.slice(0,1,256,2).fill_(second ? -3.0 : 2.0);
      }
      if (!at::equal(rows.cpu(),reference.to(at::kBFloat16)))
        throw std::runtime_error("packed Engram rows differ");
      stream.synchronize();
      group.barrier();
    }
    std::cout<<"Engram unequal peer shards eager/graph exact rank "<<rank<<'\n';
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
