#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAGraph.h>
#include <iostream>

// The fused shard lookup versus its mask/gather semantics, including
// padding, added vocabulary, non-power-of-two hidden widths and int32 IDs.
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    const at::Device device(at::kCUDA, 0);
    const c10::cuda::CUDAGuard guard(device);
    auto& kernels = qvac_grid::qwen_package_kernels(0, argv[1]);
    for (auto dtype : {at::kHalf, at::kBFloat16, at::kFloat})
      for (auto idtype : {at::kInt, at::kLong})
        for (int rank = 0; rank < 2; ++rank) {
          qvac_grid::VocabParallelOptions o{.params_dtype = dtype,
              .org_num_embeddings = 65, .device = device,
              .tp_group = {rank, 2}, .kernels = &kernels};
          qvac_grid::VocabParallelEmbedding layer(73, 67, o);
          auto& weight = layer.param("weight").data;
          weight.copy_(at::arange(weight.numel(), weight.options()).reshape(weight.sizes()));
          auto ids = at::tensor({0, 31, 63, 64, 65, 68, 72, 73}, at::kLong).to(device, idtype);
          const auto& s = layer.shard_indices();
          auto original = (ids >= s.org_vocab_start_index) & (ids < s.org_vocab_end_index);
          auto added = (ids >= s.added_vocab_start_index) & (ids < s.added_vocab_end_index);
          auto valid = original | added;
          auto offset = original * s.org_vocab_start_index + added *
              (s.added_vocab_start_index - s.num_org_elements() - s.num_org_vocab_padding());
          auto expected = at::embedding(weight, (valid * (ids - offset)).to(at::kLong));
          expected.masked_fill_(valid.logical_not().unsqueeze(-1), 0);
          TORCH_CHECK(at::equal(layer.forward(ids), expected), "fused embedding differs");
          TORCH_CHECK(layer.forward(ids.narrow(0, 0, 0)).numel() == 0, "empty embedding");
        }
    auto rope = qvac_grid::get_rope({.head_size = 256, .rotary_dim = 64,
        .max_position = 1024, .base = 10000000.0,
        .rope_scaling = qvac_grid::json::parse(R"({"rope_type":"default","mrope_section":[11,11,10],"mrope_interleaved":true})"),
        .dtype = at::kFloat, .device = device});
    auto f32 = at::TensorOptions().device(device).dtype(at::kFloat);
    auto inv = 1.0 / at::pow(10000000.0, at::arange(0, 64, 2, f32) / 64.0);
    auto freq = at::arange(1024, f32).unsqueeze(1) * inv.unsqueeze(0);
    TORCH_CHECK(at::equal(rope->cos_sin_cache, at::cat({freq.cos(), freq.sin()}, 1)), "legacy RoPE differs");
    auto axes = at::zeros({32}, at::kLong);
    for (int axis : {1, 2})
      for (int lane = axis; lane < (axis == 1 ? 32 : 30); lane += 3) axes[lane] = axis;
    TORCH_CHECK(at::equal(rope->axis_map.cpu(), axes), "legacy MRoPE axes differ");
    // Row pruning must consume existing device metadata without a host copy
    // or synchronization. Capture rejects either on this path; replay also
    // checks that changed packed lengths select the new last rows.
    qvac_grid::LogitsProcessor processor({.vocab_size = 4});
    auto hidden = at::arange(24, f32).view({6, 4});
    auto lengths = at::tensor({2, 1, 3}, at::kInt).to(device);
    qvac_grid::LogitsMetadata metadata{
        .forward_mode = qvac_grid::ForwardMode::EXTEND,
        .extend_seq_lens = lengths};
    (void)processor._get_pruned_states(hidden, metadata);
    c10::cuda::getCurrentCUDAStream().synchronize();
    const auto stream = c10::cuda::getStreamFromPool();
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    at::cuda::CUDAGraph graph;
    graph.capture_begin();
    auto selected = processor._get_pruned_states(hidden, metadata);
    graph.capture_end();
    graph.replay();
    TORCH_CHECK(at::equal(selected.cpu(), at::tensor({4, 5, 6, 7, 8, 9, 10, 11,
                                                    20, 21, 22, 23}, at::kFloat).view({3, 4})),
                "packed logits rows differ");
    lengths.copy_(at::tensor({1, 2, 3}, at::kInt));
    graph.replay();
    TORCH_CHECK(at::equal(selected.cpu(), at::tensor({0, 1, 2, 3, 8, 9, 10, 11,
                                                    20, 21, 22, 23}, at::kFloat).view({3, 4})),
                "replayed logits rows ignored device lengths");
    std::cout << "PASS fused vocabulary, legacy RoPE and device logits pruning\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
