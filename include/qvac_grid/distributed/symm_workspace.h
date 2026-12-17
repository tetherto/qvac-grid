#pragma once

// Symmetric workspaces of a communicator group. A registry
// belongs to one NcclGroup, never to a model or a process-global TP alias.
// Consumers of a workspace must order their kernels on the same CUDA stream.
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tvm::ffi { class ObjectRef; }
namespace qvac_grid {
class SymmetricMemoryGroup;

struct WorkspaceRequest {
  std::string owner;
  std::int64_t push_slot_bytes = 0;
  std::int64_t pull_bytes = 0;
  std::int64_t semaphores = 0;
};
struct WorkspaceCapacity {
  std::int64_t push_slot_bytes = 0;
  std::int64_t pull_bytes = 0;
  std::int64_t semaphores = 0;
  [[nodiscard]] bool fits(const WorkspaceRequest& request) const noexcept;
};
// CPU layout contract, including the one-semaphore-per-SM minimum.
[[nodiscard]] WorkspaceCapacity workspace_capacity(
    const std::vector<WorkspaceRequest>& requests, std::int64_t sm_count);

using WorkspaceExchange = std::function<std::vector<std::vector<std::uint8_t>>(
    const std::vector<std::uint8_t>&)>;

class SymmetricWorkspace final {
 public:
  SymmetricWorkspace(std::shared_ptr<SymmetricMemoryGroup> group,
                     WorkspaceExchange exchange, bool multicast, std::int64_t sm_count);
  ~SymmetricWorkspace();
  void request(const WorkspaceRequest& request);
  [[nodiscard]] bool finalized() const noexcept;
  [[nodiscard]] const WorkspaceCapacity& capacity();
  [[nodiscard]] bool has_multicast() const noexcept;
  void finalize();
  void close();
  [[nodiscard]] const tvm::ffi::ObjectRef& communicator(
      void* register_kernel, std::int64_t push_blocks, std::int64_t pull_blocks,
      std::optional<std::int64_t> multicast_blocks = std::nullopt);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct WorkspaceLease {
  WorkspaceRequest request;
  std::shared_ptr<SymmetricWorkspace> workspace;
};

class SymmetricWorkspaceRegistry final {
 public:
  SymmetricWorkspaceRegistry(std::shared_ptr<SymmetricMemoryGroup> group,
                             WorkspaceExchange exchange);
  ~SymmetricWorkspaceRegistry();
  [[nodiscard]] WorkspaceLease request(WorkspaceRequest request);
  void finalize();
  void close();
  [[nodiscard]] bool has_multicast();
  [[nodiscard]] std::size_t size() const noexcept { return workspaces_.size(); }
 private:
  std::shared_ptr<SymmetricMemoryGroup> group_;
  WorkspaceExchange exchange_;
  std::optional<bool> multicast_;
  std::int64_t sm_count_ = 0;
  bool closed_ = false;
  std::vector<std::shared_ptr<SymmetricWorkspace>> workspaces_;
};

// The TVM type registry is process-global: register the communicator types once
// per process.
void register_collective_communicator(void* kernel);
}  // namespace qvac_grid
