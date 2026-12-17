#include "qvac_grid/managers/load_snapshot.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace qvac_grid {
namespace {
void check(bool ok, const char* operation) {
  if (!ok) throw std::system_error(errno, std::generic_category(), operation);
}
class FileLock {
public:
  FileLock(int fd, int mode) : fd_(fd) { check(::flock(fd_, mode) == 0, "lock load snapshot"); }
  ~FileLock() { ::flock(fd_, LOCK_UN); }
private:
  int fd_;
};
}
json::Value LoadSnapshot::to_dict(const std::set<std::string>& include) const {
  static const std::set<std::string> valid{"all", "core", "disagg", "lora", "memory", "queues", "spec"};
  std::string invalid;
  for (const auto& section : include) {
    if (!valid.contains(section)) {
      if (!invalid.empty()) invalid += ", ";
      invalid += "'" + section + "'";
    }
  }
  if (!invalid.empty())
    throw std::invalid_argument("Invalid include sections: {" + invalid +
        "}. Valid options: ['all', 'core', 'disagg', 'lora', 'memory', 'queues', 'spec']");
  json::Value::Object result;
#define CORE(name) result.emplace(#name, json::Value(name))
  CORE(timestamp); CORE(dp_rank); CORE(num_running_reqs); CORE(num_waiting_reqs);
  CORE(num_waiting_uncached_tokens); CORE(num_used_tokens); CORE(num_total_tokens);
  CORE(num_active_tokens); CORE(num_prealloc_ready_tokens); CORE(max_total_num_tokens);
  CORE(max_running_requests); CORE(token_usage); CORE(gen_throughput); CORE(cache_hit_rate);
  CORE(utilization); CORE(total_prefill_uncached_tokens); CORE(total_prefill_busy_us);
  CORE(decode_moments);
#undef CORE
  const bool all = include.empty() || include.contains("all");
  const auto add = [&](const char* name, const char* section, const json::Value& value) {
    if (!value.is_null() && (all || include.contains(section))) result.emplace(name, value);
  };
  add("memory", "memory", memory); add("speculative", "spec", speculative);
  add("lora", "lora", lora); add("disaggregation", "disagg", disaggregation);
  add("queues", "queues", queues);
  return json::Value(std::move(result));
}

ShmLoadSnapshotWriter::ShmLoadSnapshotWriter(const std::filesystem::path& path) {
  fd_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
  check(fd_ >= 0, "open load snapshot writer");
}
ShmLoadSnapshotWriter::~ShmLoadSnapshotWriter() { if (fd_ >= 0) ::close(fd_); }
void ShmLoadSnapshotWriter::write(const LoadSnapshot& snapshot) {
  auto data = snapshot.to_dict().object();
  data.emplace("accelerator", json::Value(snapshot.accelerator));
  data.emplace("decode_cuda_graph_bs", snapshot.decode_cuda_graph_bs);
  data.emplace("prefill_cuda_graph_bs", snapshot.prefill_cuda_graph_bs);
  data.emplace("scheduler_metrics", snapshot.scheduler_metrics);
  data.emplace("scheduler_counters", snapshot.scheduler_counters);
  data.emplace("scheduler_histograms", snapshot.scheduler_histograms);
  data.emplace("running_by_priority", snapshot.running_by_priority);
  data.emplace("waiting_by_priority", snapshot.waiting_by_priority);
#define META(name) data.emplace(#name, json::Value(snapshot.name))
  META(kv_available_tokens); META(kv_evictable_tokens); META(mamba_available_tokens);
  META(mamba_evictable_tokens); META(mamba_used_tokens);
#undef META
  const auto text = http_json::serialize_json(json::Value(std::move(data)));
  FileLock lock(fd_, LOCK_EX);
  std::size_t offset = 0;
  while (offset < text.size()) {
    const auto written = ::pwrite(fd_, text.data() + offset, text.size() - offset, offset);
    if (written < 0 && errno == EINTR) continue;
    check(written > 0, "write load snapshot");
    offset += static_cast<std::size_t>(written);
  }
  check(::ftruncate(fd_, text.size()) == 0, "truncate load snapshot");
}
LoadSnapshot read_load_snapshot(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  check(fd >= 0, "open load snapshot reader");
  struct Close { int fd; ~Close() { ::close(fd); } } close{fd};
  std::string text;
  {
    FileLock lock(fd, LOCK_SH);
    struct stat stat{};
    check(::fstat(fd, &stat) == 0, "stat load snapshot");
    if (stat.st_size <= 0 || stat.st_size > 1024 * 1024)
      throw std::runtime_error("invalid load snapshot size");
    text.resize(stat.st_size);
    std::size_t offset = 0;
    while (offset < text.size()) {
      const auto count = ::pread(fd, text.data() + offset, text.size() - offset, offset);
      if (count < 0 && errno == EINTR) continue;
      check(count > 0, "read load snapshot");
      offset += static_cast<std::size_t>(count);
    }
  }
  const auto data = json::parse(text);
  LoadSnapshot result;
#define INT(name) result.name = data.at(#name).integer()
  INT(dp_rank); INT(num_running_reqs); INT(num_waiting_reqs); INT(num_waiting_uncached_tokens);
  INT(num_used_tokens); INT(num_total_tokens); INT(num_active_tokens); INT(num_prealloc_ready_tokens);
  INT(max_total_num_tokens); INT(max_running_requests); INT(total_prefill_uncached_tokens);
  INT(total_prefill_busy_us); INT(kv_available_tokens); INT(kv_evictable_tokens);
  INT(mamba_available_tokens); INT(mamba_evictable_tokens); INT(mamba_used_tokens);
#undef INT
#define NUM(name) result.name = data.at(#name).number()
  NUM(timestamp); NUM(token_usage); NUM(gen_throughput); NUM(cache_hit_rate); NUM(utilization);
#undef NUM
  result.accelerator = data.at("accelerator").string();
  result.scheduler_metrics = data.at("scheduler_metrics");
  result.decode_moments = data.at("decode_moments");
  const auto section = [&](const char* key, json::Value& value) {
    if (const auto it = data.object().find(key); it != data.object().end()) value = it->second;
  };
  section("memory", result.memory); section("speculative", result.speculative);
  section("decode_cuda_graph_bs", result.decode_cuda_graph_bs);
  section("prefill_cuda_graph_bs", result.prefill_cuda_graph_bs);
  section("lora", result.lora); section("disaggregation", result.disaggregation);
  section("queues", result.queues);
  section("scheduler_counters", result.scheduler_counters);
  section("scheduler_histograms", result.scheduler_histograms);
  section("running_by_priority", result.running_by_priority);
  section("waiting_by_priority", result.waiting_by_priority);
  return result;
}
} // namespace qvac_grid
