#include <ATen/ATen.h>
#include <torch/torch.h>

#include <iostream>
#include <string>

#include "qvac_grid/model_loader/torch_checkpoint.h"

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY\n";
      return 2;
    }
    if (!torch::cuda::is_available()) {
      std::cerr << "CUDA is not available through LibTorch\n";
      return 3;
    }

    constexpr const char* name =
        "model.language_model.layers.0.mlp.experts.0."
        "gate_proj.weight_scale_inv";
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const at::Tensor cpu = checkpoint.load(name);
    const at::Tensor gpu = checkpoint.load(name, at::Device(at::kCUDA, 0));
    const at::Tensor round_trip = gpu.to(at::kCPU);
    const at::Tensor narrow = checkpoint.load_narrow(
        name, 1, 4, 8, at::Device(at::kCUDA, 0));
    const at::Tensor gathered = checkpoint.load_narrows(
        name, 1, {{0, 3}, {11, 5}}, at::Device(at::kCUDA, 0));
    const at::Tensor stacked = checkpoint.load_stack(
        {name, name}, at::Device(at::kCUDA, 0), at::kFloat);

    const bool shape_ok = cpu.sizes() == at::IntArrayRef({5, 20});
    const bool dtype_ok = cpu.scalar_type() == at::kBFloat16;
    const bool values_ok = at::equal(cpu, round_trip);
    const bool narrow_ok =
        at::equal(narrow.to(at::kCPU), cpu.narrow(1, 4, 8));
    const bool gathered_ok =
        at::equal(
            gathered.to(at::kCPU),
            at::cat({cpu.narrow(1, 0, 3), cpu.narrow(1, 11, 5)}, 1));
    const bool stacked_ok =
        at::equal(
            stacked.to(at::kCPU),
            at::stack({cpu, cpu}).to(at::kFloat));
    const auto table = checkpoint.load_pinned_concatenated_rows(
        {name, name}, "pinned-range-smoke");
    const auto crossing = checkpoint.load_pinned_concatenated_rows(
        {name, name}, "pinned-range-smoke", 4, 3);
    const auto tail = checkpoint.load_pinned_concatenated_rows(
        {name, name}, "pinned-range-smoke", 8);
    const auto cached = checkpoint.load_pinned_concatenated_rows(
        {name, name}, "pinned-range-smoke", 4, 3);
    const auto storage = checkpoint.allocate_pinned_concatenated_rows(
        {name, name}, "allocated-range-smoke", 4, 3);
    const auto same_storage = checkpoint.allocate_pinned_concatenated_rows(
        {name, name}, "allocated-range-smoke", 4, 3);
    storage.zero_();
    const auto filled_storage = checkpoint.load_pinned_concatenated_rows(
        {name, name}, "allocated-range-smoke", 4, 3);
    const bool allocated_ok = storage.is_pinned() &&
                              storage.data_ptr() == same_storage.data_ptr() &&
                              storage.data_ptr() == filled_storage.data_ptr() &&
                              at::equal(filled_storage, crossing);
    bool invalid_range_rejected = false;
    try {
      (void)checkpoint.load_pinned_concatenated_rows(
          {name, name}, "pinned-range-smoke", 9, 2);
    } catch (const std::invalid_argument&) {
      invalid_range_rejected = true;
    }
    const bool pinned_range_ok = table.is_pinned() && crossing.is_pinned() &&
        at::equal(table, at::cat({cpu, cpu}, 0)) &&
        at::equal(crossing, table.narrow(0, 4, 3)) &&
        at::equal(tail, table.narrow(0, 8, 2)) &&
        crossing.data_ptr() == cached.data_ptr() && invalid_range_rejected;

    std::cout << "tensor=" << name << "\n"
              << "shape=" << cpu.sizes() << "\n"
              << "dtype=" << cpu.scalar_type() << "\n"
              << "device=" << gpu.device() << "\n"
              << "mapped_shards=" << checkpoint.mapped_shard_count() << "\n"
              << "round_trip_exact=" << (values_ok ? "true" : "false")
              << "\nnarrow_exact=" << (narrow_ok ? "true" : "false")
              << "\ngathered_exact=" << (gathered_ok ? "true" : "false")
              << "\nstacked_exact=" << (stacked_ok ? "true" : "false")
              << "\npinned_range_exact=" << (pinned_range_ok ? "true" : "false")
              << "\n";
    return shape_ok && dtype_ok && values_ok && narrow_ok && gathered_ok &&
                   stacked_ok && pinned_range_ok && allocated_ok
               ? 0
               : 4;
  } catch (const c10::Error& error) {
    std::cerr << error.what() << "\n";
    return 5;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 6;
  }
}
