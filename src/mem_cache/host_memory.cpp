#include "qvac_grid/mem_cache/host_memory.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace qvac_grid {
namespace {
namespace fs = std::filesystem;
using I = std::int64_t;

std::string read(const fs::path& path) {
  std::ifstream file(path);
  if (!file) throw std::system_error(errno ? errno : EIO, std::generic_category(), path.string());
  std::ostringstream buffer;
  buffer << file.rdbuf();
  if (file.bad()) throw std::system_error(EIO, std::generic_category(), path.string());
  return buffer.str();
}
bool missing(const std::system_error& e) { return e.code() == std::errc::no_such_file_or_directory; }
std::string trim(std::string s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  return first == std::string::npos ? "" : s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}
I integer(std::string s) {
  s = trim(std::move(s));
  if (!s.empty() && s.front() == '+') s.erase(0, 1);
  I result;
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), result);
  if (ec != std::errc{} || end != s.data() + s.size())
    throw std::invalid_argument("Invalid cgroup memory integer: " + s);
  return result;
}
I add(I a, I b) {
  if ((b > 0 && a > std::numeric_limits<I>::max() - b) ||
      (b < 0 && a < std::numeric_limits<I>::min() - b))
    throw std::invalid_argument("Host memory accounting overflows int64");
  return a + b;
}
I subtract(I a, I b) {
  if ((b > 0 && a < std::numeric_limits<I>::min() + b) ||
      (b < 0 && a > std::numeric_limits<I>::max() + b))
    throw std::invalid_argument("Host memory accounting overflows int64");
  return a - b;
}
I multiply(I a, I b) {
  if (a < 0 || b <= 0 || a > std::numeric_limits<I>::max() / b)
    throw std::invalid_argument("Host memory size overflows int64");
  return a * b;
}
std::vector<std::string> words(const std::string& value) {
  std::istringstream stream(value);
  std::vector<std::string> result;
  for (std::string word; stream >> word;) result.push_back(std::move(word));
  return result;
}
bool contains(const std::string& csv, const std::string& key) {
  return ("," + csv + ",").find("," + key + ",") != std::string::npos;
}
std::string unescape(const std::string& value) {
  std::string result;
  for (std::size_t i = 0; i < value.size(); ++i) {
    if (value[i] == '\\' && i + 3 < value.size() &&
        value[i + 1] >= '0' && value[i + 1] <= '7' &&
        value[i + 2] >= '0' && value[i + 2] <= '7' &&
        value[i + 3] >= '0' && value[i + 3] <= '7') {
      result += static_cast<char>((value[i + 1] - '0') * 64 +
                                  (value[i + 2] - '0') * 8 + value[i + 3] - '0');
      i += 3;
    } else result += value[i];
  }
  return result;
}
std::optional<fs::path> relative_to(const fs::path& child, const fs::path& root) {
  auto c = child.begin();
  for (auto r = root.begin(); r != root.end(); ++r, ++c)
    if (c == child.end() || *c != *r) return {};
  fs::path relative;
  for (; c != child.end(); ++c) relative /= *c;
  return relative;
}
fs::path pure_path(const fs::path& input) {
  fs::path result;
  for (const auto& part : input)
    if (!part.empty() && part != ".") result /= part;
  return result;
}
std::map<std::string, I> memory_stat(const fs::path& directory) {
  std::map<std::string, I> stat;
  std::istringstream input(read(directory / "memory.stat"));
  for (std::string line; std::getline(input, line);) {
    auto fields = words(line);
    if (fields.size() != 2) throw std::invalid_argument("Invalid memory.stat entry");
    stat[fields[0]] = integer(fields[1]);
  }
  return stat;
}
std::optional<I> protected_children_bytes(const fs::path& directory) {
  I protected_bytes = 0;
  try {
    for (const auto& child : fs::directory_iterator(directory)) {
      std::error_code error;
      const auto status = fs::status(child.path(), error);
      if (error) throw std::system_error(error, child.path().string());
      if (!fs::is_directory(status)) continue;
      std::string minimum;
      try { minimum = trim(read(child.path() / "memory.min")); }
      catch (const std::system_error& e) { if (missing(e)) continue; throw; }
      const I usage = integer(read(child.path() / "memory.current"));
      protected_bytes = add(protected_bytes, minimum == "max" ? usage : std::min(integer(minimum), usage));
    }
  } catch (const std::system_error&) { return {}; }
    catch (const std::invalid_argument&) { return {}; }
  return protected_bytes;
}

std::optional<I> cgroup_headroom(const std::string& controller,
    const std::vector<std::string>& limits_v2, const std::string& usage_v2,
    const std::vector<std::string>& limits_v1, const std::string& usage_v1,
    const fs::path& proc_root) {
  std::string groups, mounts;
  try { groups = read(proc_root / "self/cgroup"); mounts = read(proc_root / "self/mountinfo"); }
  catch (const std::system_error& e) { if (missing(e)) return {}; throw; }
  std::map<std::string, fs::path> memberships;
  std::istringstream group_input(groups);
  for (std::string line; std::getline(group_input, line);) {
    auto colon = line.find(':'), next = colon == std::string::npos ? colon : line.find(':', colon + 1);
    if (next == std::string::npos) throw std::invalid_argument("Invalid process cgroup membership");
    auto controllers = line.substr(colon + 1, next - colon - 1);
    if (controllers.empty()) memberships["cgroup2"] = pure_path(line.substr(next + 1));
    else if (contains(controllers, controller)) memberships["cgroup"] = pure_path(line.substr(next + 1));
  }
  std::optional<I> headroom;
  bool resolved = false;
  std::istringstream mount_input(mounts);
  for (std::string line; std::getline(mount_input, line);) {
    auto sep = line.find(" - ");
    if (sep == std::string::npos) throw std::invalid_argument("Invalid process mountinfo");
    const auto after = words(line.substr(sep + 3));
    if (after.size() < 3) throw std::invalid_argument("Invalid mountinfo filesystem");
    const auto& filesystem = after[0];
    if (!memberships.contains(filesystem) ||
        (filesystem == "cgroup" && !contains(after[2], controller))) continue;
    const auto before = words(line.substr(0, sep));
    if (before.size() < 5) throw std::invalid_argument("Invalid mountinfo root");
    const auto root = pure_path(unescape(before[3])), mount = pure_path(unescape(before[4]));
    const auto& membership = memberships.at(filesystem);
    auto relative = relative_to(membership, root);
    if (!relative && root != "/") relative = relative_to(membership, "/");
    if (!relative) continue;
    for (const auto& part : *relative)
      if (part == "..") throw std::invalid_argument("Cannot resolve cgroup " + controller + " path: " + membership.string());
    auto directory = mount / *relative;
    if (relative->empty()) directory = mount;
    if (!fs::is_directory(directory)) continue;
    resolved = true;
    const bool v2 = filesystem == "cgroup2";
    const auto& limits = v2 ? limits_v2 : limits_v1;
    const auto& usage_name = v2 ? usage_v2 : usage_v1;
    while (true) {
      std::optional<I> usage;
      for (const auto& name : limits) {
        std::string value;
        try { value = trim(read(directory / name)); }
        catch (const std::system_error& e) { if (missing(e)) continue; throw; }
        if (value == "max") continue;
        const I limit = integer(value);
        if (!usage) {
          usage = integer(read(directory / usage_name));
          if (controller == "memory") {
            const auto stat = memory_stat(directory);
            const auto active = stat.find(v2 ? "active_file" : "total_active_file");
            const auto inactive = stat.find(v2 ? "inactive_file" : "total_inactive_file");
            if (active == stat.end() || inactive == stat.end())
              throw std::invalid_argument("Missing file LRU counters in memory.stat");
            I cache = add(active->second, inactive->second);
            if (v2 && cache > 0) {
              const auto protected_bytes = protected_children_bytes(directory);
              cache = protected_bytes ? std::max<I>(0, subtract(cache, *protected_bytes)) : 0;
            }
            usage = std::max<I>(0, subtract(*usage, cache));
          }
        }
        const I remaining = std::max<I>(0, subtract(limit, *usage));
        headroom = headroom ? std::min(*headroom, remaining) : remaining;
      }
      if (directory == mount) break;
      directory = directory.parent_path();
    }
  }
  if (!memberships.empty() && !resolved)
    throw std::runtime_error("Cannot locate the process " + controller + " cgroup in mounted cgroup filesystems");
  return headroom;
}
}  // namespace

std::optional<I> cgroup_memory_headroom_bytes(const fs::path& proc_root) {
  return cgroup_headroom("memory", {"memory.max", "memory.high"}, "memory.current",
                         {"memory.limit_in_bytes"}, "memory.usage_in_bytes", proc_root);
}
std::optional<I> cgroup_hugetlb_headroom_bytes(I page, const fs::path& proc_root) {
  if (page <= 0) throw std::invalid_argument("HiCache hugetlb page size must be positive");
  const I gib = 1LL << 30, mib = 1LL << 20;
  const auto label = page % gib == 0 ? std::to_string(page / gib) + "GB" : std::to_string(page / mib) + "MB";
  const auto prefix = "hugetlb." + label;
  return cgroup_headroom("hugetlb", {prefix + ".max"}, prefix + ".current",
                         {prefix + ".limit_in_bytes"}, prefix + ".usage_in_bytes", proc_root);
}
I available_host_memory_bytes(bool allow_fallback, const fs::path& proc_root) {
  // psutil's Linux available count is MemAvailable. A non-Linux host cannot
  // construct the mmap/CUDA tier; no alternative host-memory sizing is guessed.
  std::optional<I> available;
  std::istringstream input(read(proc_root / "meminfo"));
  for (std::string line; std::getline(input, line);) {
    auto fields = words(line);
    if (fields.size() >= 2 && fields[0] == "MemAvailable:")
      available = multiply(integer(fields[1]), 1024);
  }
  if (!available) throw std::runtime_error("MemAvailable not found in procfs meminfo");
  try {
    auto cgroup = cgroup_memory_headroom_bytes(proc_root);
    return cgroup ? std::min(*available, *cgroup) : *available;
  } catch (const std::runtime_error& e) {
    if (!allow_fallback)
      throw std::runtime_error("Cannot automatically size HiCache host memory; set --hicache-size explicitly (GB per rank), leaving room for other memory use within the container limit.");
    std::cerr << "HiCache: Cannot determine cgroup memory headroom: " << e.what()
              << ". Checking explicitly sized pools against host available memory; ensure all local ranks' pools fit within the container memory limit.\n";
    return *available;
  }
}
I hugetlb_pool_free_bytes(HostPagePolicy policy, const fs::path& proc_root, const fs::path& hugepage_root) {
  if (policy.mode == HugepageMode::Off || policy.page_size == 0) return 0;
  const auto directory = hugepage_root / ("hugepages-" + std::to_string(policy.page_size / 1024) + "kB");
  I free_bytes;
  try {
    const I free = integer(read(directory / "free_hugepages"));
    const I reserved = integer(read(directory / "resv_hugepages"));
    free_bytes = multiply(std::max<I>(0, subtract(free, reserved)), policy.page_size);
  } catch (const std::exception& e) {
    std::cerr << "HiCache: Cannot read the hugetlb pool at " << directory << " (" << e.what() << "); not crediting it.\n";
    return 0;
  }
  auto cgroup = cgroup_hugetlb_headroom_bytes(policy.page_size, proc_root);
  return cgroup ? std::min(free_bytes, *cgroup) : free_bytes;
}
HostMemorySampler make_host_memory_sampler(I ranks, HostPagePolicy policy,
                                          fs::path proc_root, fs::path hugepage_root) {
  if (ranks < 1) throw std::invalid_argument("HiCache local launch rank count must be positive");
  return [ranks, policy, proc = std::move(proc_root), huge = std::move(hugepage_root)](bool auto_size) {
    return HostMemorySnapshot{available_host_memory_bytes(!auto_size, proc),
                             hugetlb_pool_free_bytes(policy, proc, huge), ranks};
  };
}
}  // namespace qvac_grid
