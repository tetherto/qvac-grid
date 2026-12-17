#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include <torch/torch.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
namespace {
void require(bool ok) { if (!ok) throw std::runtime_error("speculative graph lifecycle failure"); }
struct Inputs final : SpeculativeGraphInput {
  Inputs(at::Tensor x, float scale, int& releases) : x(std::move(x)), scale(scale), releases(releases) {}
  ~Inputs() override { ++releases; }
  at::Tensor x; float scale; int& releases;
  int prepared=0, cleaned=0;
  void prepare_capture() override { ++prepared; }
  at::Tensor forward() override { require(get_is_capture_mode()); return x*scale; }
  void after_warmup() override { ++cleaned; }
};
struct Prefill final : PrefillCudaGraphModel {
  explicit Prefill(PrefillCudaGraphRunner& runner) : runner(runner) {}
  PrefillCudaGraphRunner& runner;
  bool fail=false;
  int eager_calls=0;
  void capture_prefill_shape(std::int64_t n,std::int64_t) override {
    if(fail && n==4) throw std::runtime_error("injected prefill capture failure");
    (void)run(at::zeros({n},at::TensorOptions().device(at::kCUDA).dtype(at::kFloat)));
  }
  void finish_prefill_capture() override {}
  at::Tensor run(const at::Tensor& x) {
    return runner.run_breakable({x},[this](const auto& in) {
      auto dense=in[0]*2;
      auto bridge=BreakableCudaGraph::eager({dense},[this](const auto& values) {
        ++eager_calls;return BreakableCudaGraph::Tensors{values[0]+3};
      });
      return BreakableCudaGraph::Tensors{bridge[0]*5};
    })[0];
  }
};
}
int main() {
  try {
    if (!torch::cuda::is_available()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: speculative graphs need CUDA\n"; return 0;
    }
    c10::cuda::CUDAGuard guard(0);
    using Phase = SpeculativeCudaGraphRunner::Phase;
    auto input = at::zeros({8}, at::TensorOptions().device(at::kCUDA).dtype(at::kFloat));
    at::Tensor draft, verify, extend;
    auto stream = c10::cuda::getStreamFromPool(false, 0);
    // Grouped staging must preserve captured addresses while shrinking and
    // regrowing a batch, including int64-to-int32 metadata conversion.
    {
      auto ids = at::zeros({4}, input.options().dtype(at::kLong));
      auto lengths = at::zeros({4}, input.options().dtype(at::kInt));
      at::Tensor result;
      SpeculativeCudaGraphRunner staging(0);
      staging.capture(Phase::Draft, 4, stream, [&] { result = ids + lengths; });
      for (auto count : {4, 1, 3, 0, 4}) {
        auto source = at::arange(count, ids.options()) + 17;
        GraphInputCopyBatch copies;
        copies.add_rows(ids, source, -1);
        copies.add_rows(lengths, source, 1);
        copies.copy();
        staging.replay(Phase::Draft, 4);
        auto expected = at::zeros({4}, at::TensorOptions().dtype(at::kLong));
        expected.narrow(0, 0, count).copy_(at::arange(count, expected.options()) * 2 + 34);
        require(at::equal(result.cpu(), expected));
      }
    }
    {
      SpeculativeCudaGraphRunner runner(0);
      runner.capture(Phase::Draft, 4, stream, [&] {
        require(get_is_capture_mode()); draft = input.narrow(0,0,4) * 2;
      });
      runner.capture(Phase::Verify, 4, stream, [&] {
        require(get_is_capture_mode()); verify = draft + 3;
      });
      runner.capture(Phase::Extend, 4, stream, [&] {
        require(get_is_capture_mode()); extend = verify * 5;
      });
      // An attention-TP alignment filter can leave gaps even when every
      // request count was requested at startup. No-padding replay stays eager
      // if the largest raw shard count has no capture for this phase.
      for (const auto phase : {Phase::Draft, Phase::Verify, Phase::Extend}) {
        require(runner.replay_bucket(phase, 3) == 4);
        require(!runner.replay_bucket(phase, 3, true));
        require(runner.replay_bucket(phase, 4, true) == 4);
      }
      require(!get_is_capture_mode());
      input.fill_(7);
      runner.replay(Phase::Draft, 4);
      runner.replay(Phase::Verify, 4);
      runner.replay(Phase::Extend, 4);
      require(at::equal(extend.cpu(), at::full({4}, 85, at::kFloat)));
      input.fill_(1);
      runner.replay(Phase::Draft, 4);
      runner.replay(Phase::Verify, 4);
      runner.replay(Phase::Extend, 4);
      require(at::equal(extend.cpu(), at::full({4}, 25, at::kFloat)));
      require(runner.contains(Phase::Verify,4) && !runner.contains(Phase::Verify,8));
      const auto state = runner.state(Phase::Verify, 3);
      require(state.batch_sizes == std::vector<std::int64_t>{4} && state.capture_count == 1 &&
          state.captured_graphs == std::vector<DecodeGraphKey>{{ForwardMode::TARGET_VERIFY,3,4}});
      bool rejected = false;
      try { runner.replay(Phase::Verify,8); } catch (const std::logic_error&) { rejected = true; }
      require(rejected);
      rejected = false;
      try { runner.capture(Phase::Draft,4,stream,[] {}); } catch (const std::logic_error&) { rejected = true; }
      require(rejected);
    }
    // Outputs remain valid after capture teardown; next construction starts
    // with no stale bucket or pool lease.
    require(at::equal(extend.cpu(), at::full({4},25,at::kFloat)));
    SpeculativeCudaGraphRunner next(0);
    require(!next.contains(Phase::Verify,4));
    require(next.state(Phase::Verify,3).batch_sizes.empty());
    int releases=0;
    {
      SpeculativeCudaGraphRunner owned(0);
      for(auto phase:{Phase::Draft,Phase::Verify,Phase::Extend}) {
        for(auto batch:{4,2}) {
          auto inputs=std::make_unique<Inputs>(input.narrow(0,0,batch),float(batch),releases);
          auto* identity=inputs.get();
          owned.capture(phase,batch,{0},nullptr,std::move(inputs));
          require(identity==&owned.input(phase,batch) && identity->prepared==1 && identity->cleaned==2);
          require(owned.node_count(phase,batch)>0);
        }
        require(owned.bucket(phase,1)==2 && owned.bucket(phase,3)==4);
        require(!owned.empty(phase));
        require(owned.state(phase,3).batch_sizes == std::vector<std::int64_t>({2,4}));
        input.fill_(3);
        owned.activate(phase,2);owned.replay(phase,2);
        require(at::equal(owned.output(phase,2).cpu(),at::full({2},6,at::kFloat)));
        input.fill_(5);
        owned.activate(phase,4);owned.replay(phase,4);
        require(at::equal(owned.output(phase,4).cpu(),at::full({4},20,at::kFloat)));
        bool rejected=false;
        try { owned.bucket(phase,5); } catch(const std::invalid_argument&) { rejected=true; }
        require(rejected);
      }
    }
    require(releases==6);

    // An input owned only by a capture closure must outlive recording and
    // every parked adaptive variant, through graph teardown.
    std::weak_ptr<at::Tensor> retained;
    at::Tensor retained_output;
    {
      SpeculativeCudaGraphRunner owner(0);
      {
        // Lazy state belongs to the invoked closure, not a pre-warmup copy.
        owner.capture(Phase::Verify, 4, stream,
            [only_input = std::shared_ptr<at::Tensor>{}, input,
             &retained, &retained_output]() mutable {
          if (!only_input) {
            only_input = std::make_shared<at::Tensor>(at::full_like(input, 11));
            retained = only_input;
          }
          retained_output = *only_input * 3;
        });
      }
      require(!retained.expired());
      owner.select_variant(1);
      require(!retained.expired());
      // Ordinary allocator churn must not steal the captured input.
      auto churn = at::full_like(input, -99);
      owner.select_variant(0);
      owner.replay(Phase::Verify, 4);
      require(at::equal(retained_output.cpu(), at::full({8}, 33, at::kFloat)));
      retained.lock()->fill_(7);
      owner.replay(Phase::Verify, 4);
      require(at::equal(retained_output.cpu(), at::full({8}, 21, at::kFloat)));
      require(at::equal(churn.cpu(), at::full({8}, -99, at::kFloat)));

      // Failed warmup must release its owned inputs without publishing a key.
      std::weak_ptr<at::Tensor> failed_input;
      bool rejected = false;
      try {
        auto value = std::make_shared<at::Tensor>(at::ones_like(input));
        failed_input = value;
        owner.capture(Phase::Draft, 2, stream, [value] {
          throw std::runtime_error("injected owned-input failure");
        });
      } catch (const std::runtime_error&) { rejected = true; }
      require(rejected && failed_input.expired() && !owner.contains(Phase::Draft, 2));
    }
    require(retained.expired());
    require(at::equal(retained_output.cpu(), at::full({8}, 21, at::kFloat)));

    // Different runner owners share one capture pool. Releasing a
    // sibling or a failed startup must not destroy another owner's lease.
    auto pool=at::cuda::graph_pool_handle();
    auto target=std::make_unique<SpeculativeCudaGraphRunner>(0,pool);
    auto draft_owner=std::make_unique<SpeculativeCudaGraphRunner>(0,pool);
    target->capture(Phase::Verify,4,stream,[&]{verify=input.narrow(0,0,4)+3;});
    // Fail after leasing but before recording a graph, then reuse the id.
    {
      SpeculativeCudaGraphRunner failed(0,pool);
      bool rejected=false;
      try { failed.capture(Phase::Draft,4,stream,[]{
        require(get_is_capture_mode()); throw std::runtime_error("warmup failure");
      }); }
      catch(const std::runtime_error&) {rejected=true;}
      require(rejected && !get_is_capture_mode());
    }
    draft_owner->capture(Phase::Draft,4,stream,[&]{draft=input.narrow(0,0,4)*2;});
    auto target_prefill=std::make_unique<PrefillCudaGraphRunner>(std::vector<std::int64_t>{4,8},std::vector<int>{0},8);
    target_prefill->configure_breakable(pool);
    Prefill target_model(*target_prefill);target_prefill->capture(target_model);
    {
      PrefillCudaGraphRunner failed({4,8},{0},8);failed.configure_breakable(pool);
      Prefill bad(failed);bad.fail=true;
      bool rejected=false;
      try {failed.capture(bad);}catch(const std::runtime_error&){rejected=true;}
      require(rejected && !failed.ready());
    }
    PrefillCudaGraphRunner draft_prefill({4,8},{0},8);draft_prefill.configure_breakable(pool);
    Prefill draft_model(draft_prefill);draft_prefill.capture(draft_model);
    input.fill_(7);
    auto saved=target_model.run(input);
    require(at::equal(saved.cpu(),at::full({8},85,at::kFloat)));
    target->replay(Phase::Verify,4);
    require(at::equal(verify.cpu(),at::full({4},10,at::kFloat)));
    target_prefill.reset();target.reset();
    c10::cuda::CUDACachingAllocator::emptyCache();
    input.fill_(2);draft_owner->replay(Phase::Draft,4);
    require(at::equal(draft.cpu(),at::full({4},4,at::kFloat)));
    auto before=draft_model.eager_calls;
    for(int i=0;i<8;++i) {
      auto n=i%2?4:8;input.fill_(i);
      auto result=draft_model.run(input.narrow(0,0,n));
      require(at::equal(result.cpu(),at::full({n},float((i*2+3)*5),at::kFloat)));
    }
    require(draft_model.eager_calls==before+8 && draft_prefill.breakable_replays()==10);
    require(at::equal(saved.cpu(),at::full({8},85,at::kFloat)));
    bool rejected=false;
    try {draft_model.run(input.narrow(0,0,3));}catch(const std::logic_error&){rejected=true;}
    require(rejected);
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
