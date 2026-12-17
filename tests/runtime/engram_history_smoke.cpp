#include "qvac_grid/layers/engram_history.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
void check(bool value) { if (!value) throw std::runtime_error("Engram predecessor invariant failed"); }
int main() {
  try {
    const std::vector<std::int64_t> tokens{11,12,13,14,15,16,17,18};
    check(engram_history_row(tokens,0,3)==std::vector<std::int32_t>({0,0,0}));
    check(engram_history_row(tokens,2,3)==std::vector<std::int32_t>({0,11,12}));
    check(engram_history_row(tokens,5,3)==std::vector<std::int32_t>({13,14,15}));
    check(engram_history_row(tokens,8,3)==std::vector<std::int32_t>({16,17,18}));
    // Reusing a slot after retracting does not retain later generated tokens.
    check(engram_history_row(tokens,4,3)==std::vector<std::int32_t>({12,13,14}));
    ScheduleBatch batch;
    batch.forward_mode=ForwardMode::EXTEND;
    batch.input_ids={16};batch.req_pool_indices={1};batch.seq_lens={6};batch.out_cache_loc={261};
    batch.extend_seq_lens=std::vector<std::int32_t>{1};
    batch.extend_prefix_lens=std::vector<std::int32_t>{5};batch.extend_num_tokens=1;
    batch.engram_history=std::make_shared<at::Tensor>(
        at::tensor({13,14,15},at::TensorOptions().dtype(at::kInt)).view({1,3}));
    auto forward=ForwardBatch::init_new(batch,at::Device(at::kCPU));
    batch.engram_history->fill_(99);
    check(forward.engram_history[0][2].item<int>()==15 && forward.all_tensors_on_device());
    // The next text token follows cached image sentinels. Transport retains
    // their full values for the model's own image-ID mapping, even on retry.
    const std::vector<std::int64_t> wide{7,(1LL<<45)+3,(1LL<<60)+5,9};
    const auto tail=engram_history_row_wide(wide,3,3);
    check(tail==std::vector<std::int64_t>({7,wide[1],wide[2]}));
    check(engram_history_row_wide(wide,2,3)==std::vector<std::int64_t>({0,7,wide[1]}));
    batch.input_ids={9};batch.seq_lens={4};batch.extend_prefix_lens=std::vector<std::int32_t>{3};
    batch.engram_history=std::make_shared<at::Tensor>(at::tensor(tail,at::kLong).view({1,3}));
    auto wide_forward=ForwardBatch::init_new(batch,at::Device(at::kCPU));
    batch.engram_history->zero_();
    check(wide_forward.engram_history.scalar_type()==at::kLong &&
          wide_forward.engram_history[0][2].item<std::int64_t>()==wide[2]);
    int rejected=0;
    for (auto prefix : {-1,9})try { (void)engram_history_row(tokens,prefix,3); }
      catch(const std::invalid_argument&) { ++rejected; }
    try { (void)engram_history_row(tokens,1,0); } catch(const std::invalid_argument&) { ++rejected; }
    batch.engram_history=std::make_shared<at::Tensor>(at::zeros({2,3},at::kInt));
    try { (void)ForwardBatch::init_new(batch,at::Device(at::kCPU)); }
      catch(const std::invalid_argument&) { ++rejected; }
    batch.engram_history=std::make_shared<at::Tensor>(at::zeros({1,3},at::kFloat));
    try { (void)ForwardBatch::init_new(batch,at::Device(at::kCPU)); }
      catch(const std::invalid_argument&) { ++rejected; }
    try{(void)engram_history_row(wide,3,3);}catch(const std::invalid_argument&){++rejected;}
    check(rejected==6);
    std::cout << "Engram int32 default and wide cached-image/chunk/retracted predecessors, owned batches and six rejections pass\n";
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
