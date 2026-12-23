#include "qvac_grid/kernels/triton_compile_sidecar.h"

#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

extern char** environ;

namespace qvac_grid {
namespace {

// The sidecar process ended (EOF on its output, or a broken pipe): the
// request may be retried on a fresh one.
struct SidecarLost : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string json_string(const std::string& text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char escaped[8];
          std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
          out += escaped;
        } else {
          out += c;
        }
    }
  }
  return out + "\"";
}

std::string describe_status(int status) {
  if (WIFEXITED(status)) return "exited with status " + std::to_string(WEXITSTATUS(status));
  if (WIFSIGNALED(status))
    return "killed by signal " + std::to_string(WTERMSIG(status)) + " (" +
           std::string(::strsignal(WTERMSIG(status))) + ")";
  return "ended with wait status " + std::to_string(status);
}

std::string device_fields(const CompileDevice& device) {
  return ",\"device\":" + std::to_string(device.index) +
         ",\"multiprocessors\":" + std::to_string(device.multiprocessors);
}

}  // namespace

TritonCompileOptions TritonCompileOptions::defaults() {
  // Build defaults first; the environment overrides them (the server exports
  // its --triton-compile-* flags there, so a flag wins over an inherited
  // variable, which wins over the build).
  TritonCompileOptions options;
  options.bundle = kernel_bundle_settings();
  options.python = QVAC_GRID_TRITON_COMPILE_PYTHON;
  options.script = QVAC_GRID_TRITON_COMPILE_SCRIPT;
  options.sglang_source = QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE;
  options.ptxas = QVAC_GRID_TRITON_COMPILE_PTXAS;
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg)
    options.cache_dir = std::string(xdg) + "/qvac-grid/triton-compile";
  else if (const char* home = std::getenv("HOME"); home && *home)
    options.cache_dir = std::string(home) + "/.cache/qvac-grid/triton-compile";
  const std::pair<const char*, std::string*> overrides[] = {
      {"QVAC_GRID_TRITON_COMPILE_PYTHON", &options.python},
      {"QVAC_GRID_TRITON_COMPILE_SCRIPT", &options.script},
      {"QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE", &options.sglang_source},
      {"QVAC_GRID_TRITON_COMPILE_CACHE_DIR", &options.cache_dir}};
  for (const auto& [name, value] : overrides)
    if (const char* set = std::getenv(name); set && *set) *value = set;
  if (const char* timeout = std::getenv("QVAC_GRID_TRITON_COMPILE_TIMEOUT_SECONDS");
      timeout && *timeout) {
    char* end = nullptr;
    errno = 0;
    const long seconds = std::strtol(timeout, &end, 10);
    if (errno != 0 || end == timeout || *end != '\0' || seconds <= 0 || seconds > INT_MAX)
      throw std::invalid_argument(
          std::string("QVAC_GRID_TRITON_COMPILE_TIMEOUT_SECONDS=") + timeout +
          " is not a positive number of seconds");
    options.timeout_seconds = static_cast<int>(seconds);
  }
  return options;
}

TritonCompileSidecar::TritonCompileSidecar(TritonCompileOptions options)
    : options_(std::move(options)) {
  const std::pair<const std::string*, const char*> required[] = {
      {&options_.python, "Python interpreter"},
      {&options_.script, "sidecar script"},
      {&options_.sglang_source, "SGLang source tree"},
      {&options_.cache_dir, "cache directory"}};
  for (const auto& [value, name] : required)
    if (options_.bundle.directory.empty() && value->empty())
      throw std::invalid_argument(std::string("Triton runtime compile needs a ") + name);
  if (!options_.bundle.directory.empty())
    bundle_ = std::make_unique<KernelBundle>(options_.bundle.directory, options_.package_sha256,
                                           options_.arch, options_.bundle.install_root);
  if (options_.arch <= 0) throw std::invalid_argument("Triton runtime compile needs the device SM");
  if (options_.timeout_seconds <= 0)
    throw std::invalid_argument("Triton runtime compile needs a positive reply timeout");
}

TritonCompileSidecar::~TritonCompileSidecar() {
  try {
    (void)stop();
  } catch (...) {
  }
}

std::string TritonCompileSidecar::stop() {
  if (to_child_ >= 0) ::close(to_child_);  // EOF ends the sidecar's request loop
  if (from_child_ >= 0) ::close(from_child_);
  to_child_ = from_child_ = -1;
  pending_.clear();
  if (pid_ <= 0) return "not running";
  const pid_t pid = pid_;
  pid_ = -1;
  int status = 0;
  // Give it a moment to leave on its own (it exits on EOF between requests),
  // then end its process group: a compile it started runs in a child of it.
  const auto wait_for = [&](std::chrono::milliseconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    for (;;) {
      const pid_t done = ::waitpid(pid, &status, WNOHANG);
      if (done == pid || (done < 0 && errno != EINTR)) return true;
      if (std::chrono::steady_clock::now() >= deadline) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  };
  if (!wait_for(std::chrono::milliseconds(500))) {
    ::kill(-pid, SIGTERM);
    if (!wait_for(std::chrono::milliseconds(2000))) {
      ::kill(-pid, SIGKILL);
      while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
      }
    }
  }
  // Grandchildren (a compile in flight) are not waited for; make sure they
  // do not outlive it.
  ::kill(-pid, SIGKILL);
  return describe_status(status);
}

void TritonCompileSidecar::start() {
  if (options_.python.empty() || options_.script.empty() || options_.sglang_source.empty() || options_.cache_dir.empty())
    throw std::runtime_error("CuTe DSL requires a configured compile sidecar (Python, script and SGLang sources)");
  int in_pipe[2], out_pipe[2];
  if (::pipe(in_pipe) != 0) throw std::runtime_error("Triton compile sidecar: pipe() failed");
  if (::pipe(out_pipe) != 0) {
    ::close(in_pipe[0]);
    ::close(in_pipe[1]);
    throw std::runtime_error("Triton compile sidecar: pipe() failed");
  }
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, in_pipe[0], STDIN_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
  for (const int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1]})
    posix_spawn_file_actions_addclose(&actions, fd);
  // Its own process group, so a timeout or shutdown also ends the compile
  // process it may be running.
  posix_spawnattr_t attributes;
  posix_spawnattr_init(&attributes);
  posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
  posix_spawnattr_setpgroup(&attributes, 0);
  std::vector<std::string> args = {options_.python, options_.script, "--sglang-root",
                                   options_.sglang_source, "--cache-dir", options_.cache_dir};
  if (!options_.bundle.record_directory.empty()) {
    args.insert(args.end(), {"--bundle-record-dir", options_.bundle.record_directory});
  }
  std::vector<char*> argv;
  for (auto& arg : args) argv.push_back(arg.data());
  argv.push_back(nullptr);
  // The sidecar inherits the environment; the assembler is the one the
  // package build uses (QvacGridAotKernels.cmake), and the server's
  // runtime-boundary setting does not apply to the compiler process.
  std::vector<std::string> env;
  for (char** entry = environ; *entry; ++entry) {
    const std::string value(*entry);
    if (value.rfind("TRITON_PTXAS_BLACKWELL_PATH=", 0) == 0 ||
        value.rfind("CUDA_DISABLE_PTX_JIT=", 0) == 0)
      continue;
    env.push_back(value);
  }
  if (!options_.ptxas.empty()) env.push_back("TRITON_PTXAS_BLACKWELL_PATH=" + options_.ptxas);
  std::vector<char*> envp;
  for (auto& entry : env) envp.push_back(entry.data());
  envp.push_back(nullptr);
  const int status = ::posix_spawn(&pid_, options_.python.c_str(), &actions, &attributes,
                                   argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  posix_spawnattr_destroy(&attributes);
  ::close(in_pipe[0]);
  ::close(out_pipe[1]);
  if (status != 0) {
    ::close(in_pipe[1]);
    ::close(out_pipe[0]);
    pid_ = -1;
    throw std::runtime_error("Triton compile sidecar: cannot start " + options_.python + ": " +
                             std::strerror(status));
  }
  to_child_ = in_pipe[1];
  from_child_ = out_pipe[0];
  pending_.clear();
  std::string ready_line;
  try {
    ready_line = read_line("start-up");
  } catch (const SidecarLost& lost) {
    throw SidecarLost(std::string("it failed to start: ") + lost.what());
  }
  const json::Value ready = json::parse(ready_line);
  const auto& fields = ready.object();
  if (const auto ok = fields.find("ready"); ok == fields.end() || !ok->second.boolean()) {
    const auto error = fields.find("error");
    const std::string message =
        error != fields.end() ? error->second.string() : std::string("?");
    const std::string ended = stop();
    throw std::runtime_error("Triton compile sidecar failed to start (" + ended + "): " +
                             message);
  }
}

std::string TritonCompileSidecar::read_line(const std::string& what) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(options_.timeout_seconds);
  for (;;) {
    if (const auto newline = pending_.find('\n'); newline != std::string::npos) {
      std::string line = pending_.substr(0, newline);
      pending_.erase(0, newline + 1);
      return line;
    }
    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now());
    if (remaining.count() <= 0) {
      const std::string ended = stop();
      throw std::runtime_error(
          "Triton compile sidecar did not answer " + what + " within " +
          std::to_string(options_.timeout_seconds) +
          " s (QVAC_GRID_TRITON_COMPILE_TIMEOUT_SECONDS); it was stopped (" + ended + ")");
    }
    pollfd descriptor{from_child_, POLLIN, 0};
    const int ready = ::poll(&descriptor, 1,
                             static_cast<int>(std::min<long long>(remaining.count(), INT_MAX)));
    if (ready < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("Triton compile sidecar: poll failed: ") +
                               std::strerror(errno));
    }
    if (ready == 0) continue;
    char buffer[4096];
    const ssize_t n = ::read(from_child_, buffer, sizeof(buffer));
    if (n < 0) {
      if (errno == EINTR || errno == EAGAIN) continue;
      throw SidecarLost(std::string("read failed: ") + std::strerror(errno));
    }
    if (n == 0) throw SidecarLost("it exited (see its messages above)");
    pending_.append(buffer, static_cast<std::size_t>(n));
  }
}

json::Value TritonCompileSidecar::exchange(const std::string& line, std::int64_t id,
                                           const std::string& what) {
  // A write to a sidecar that died raises SIGPIPE; block it for this thread
  // and take EPIPE instead.
  sigset_t pipe_signal, previous;
  sigemptyset(&pipe_signal);
  sigaddset(&pipe_signal, SIGPIPE);
  pthread_sigmask(SIG_BLOCK, &pipe_signal, &previous);
  int error = 0;
  for (std::size_t written = 0; written < line.size();) {
    const ssize_t n = ::write(to_child_, line.data() + written, line.size() - written);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      error = n < 0 ? errno : EPIPE;
      break;
    }
    written += static_cast<std::size_t>(n);
  }
  if (error == EPIPE && !sigismember(&previous, SIGPIPE)) {
    // Consume the SIGPIPE the failed write raised before unblocking it.
    const timespec immediately{0, 0};
    while (::sigtimedwait(&pipe_signal, nullptr, &immediately) < 0 && errno == EINTR) {
    }
  }
  pthread_sigmask(SIG_SETMASK, &previous, nullptr);
  if (error != 0) throw SidecarLost(std::string("write failed: ") + std::strerror(error));
  json::Value reply = json::parse(read_line(what));
  const auto& fields = reply.object();
  if (fields.at("id").integer() != id) {
    const std::string ended = stop();
    throw std::runtime_error("Triton compile sidecar: reply out of order; it was stopped (" +
                             ended + ")");
  }
  if (!fields.at("ok").boolean())
    throw std::runtime_error("runtime compile of " + what + " failed: " +
                             fields.at("error").string());
  return reply;
}

json::Value TritonCompileSidecar::request(const std::string& body, const std::string& what) {
  std::lock_guard lock(mutex_);
  const std::int64_t id = next_id_++;
  std::string recording;
  if (bundle_ || !options_.bundle.record_directory.empty()) {
    const auto fields = json::parse("{" + body + ",\"arch\":" + std::to_string(options_.arch) + "}");
    // CuTe DSL modules are never bundled: both request types go to the sidecar.
    const auto type = fields.object().find("type");
    const bool cute = type != fields.object().end() &&
                      (type->second.string() == "cute_dsl" || type->second.string() == "cute_dsl_prepare");
    const auto identity = kernel_bundle_identity(fields);
    if (bundle_ && !cute) return bundle_->lookup(identity);
    if (!options_.bundle.record_directory.empty() && !cute)
      recording = ",\"bundle_identity\":" + json_string(identity) +
                  ",\"bundle_package\":" + json_string(options_.package_sha256);
  }
  const std::string line = "{\"id\":" + std::to_string(id) + "," + body + recording +
                           ",\"arch\":" + std::to_string(options_.arch) + "}\n";
  // A sidecar that died (or dies on this request) is restarted once.
  for (int attempt = 0;; ++attempt) {
    try {
      if (pid_ < 0) start();
      return exchange(line, id, what);
    } catch (const SidecarLost& lost) {
      const std::string ended = stop();
      if (attempt > 0)
        throw std::runtime_error("Triton compile sidecar failed twice on " + what + " (" +
                                 ended + "): " + lost.what());
      std::cerr << "Triton compile sidecar lost on " << what << " (" << ended << ": "
                << lost.what() << "); restarting it\n";
    }
  }
}

CompiledFlashinferModule TritonCompileSidecar::compile_flashinfer(
    const std::string& operation, const std::string& recipe_sha256) {
  const auto reply = request("\"type\":\"flashinfer\",\"operation\":" + json_string(operation) +
                             ",\"recipe_sha256\":" + json_string(recipe_sha256), "FlashInfer " + operation);
  const auto& fields = reply.object();
  CompiledFlashinferModule result;
  result.path = fields.at("path").string();
  result.sha256 = fields.at("sha256").string();
  result.abi_kind = fields.at("abi_kind").string();
  for (const auto& symbol : fields.at("symbols").array()) result.symbols.push_back(symbol.string());
  result.cached = fields.at("cached").boolean();
  result.seconds = fields.at("seconds").number();
  return result;
}

std::string TritonCompileSidecar::fetch_flashinfer_cubin(const std::string& name,
                                                       const std::string& sha256) {
  const auto reply = request("\"type\":\"flashinfer_cubin\",\"name\":" + json_string(name) +
                            ",\"sha256\":" + json_string(sha256), "FlashInfer cubin " + name);
  return reply.object().at("path").string();
}

CompiledCuteModule TritonCompileSidecar::compile_cute_dsl(const std::string& entry_json,
                                                          const CompileDevice& device) {
  const json::Value reply = request(
      "\"type\":\"cute_dsl\",\"entry\":" + entry_json + device_fields(device),
      "CuTe DSL " + entry_json);
  const auto& fields = reply.object();
  CompiledCuteModule compiled;
  compiled.library = fields.at("library").string();
  for (const auto& symbol : fields.at("symbols").array())
    compiled.symbols.push_back(symbol.string());
  compiled.cute_dsl_runtime = fields.at("cute_dsl_runtime").string();
  if (const auto m = fields.find("metadata"); m != fields.end()) compiled.metadata = m->second;
  compiled.cached = fields.at("cached").boolean();
  compiled.seconds = fields.at("seconds").number();
  return compiled;
}

void TritonCompileSidecar::prepare_cute_dsl(const std::vector<std::string>& entries_json,
                                            const CompileDevice& device) {
  std::string entries = "[";
  for (const auto& entry : entries_json) entries += (entries.size() > 1 ? "," : "") + entry;
  entries += "]";
  (void)request("\"type\":\"cute_dsl_prepare\",\"entries\":" + entries + device_fields(device),
                "CuTe DSL modules of " + std::to_string(entries_json.size()) + " entries");
}

json::Value TritonCompileSidecar::compile_inductor(const std::string& entry_json,
                                                 const CompileDevice& device) {
  return request("\"type\":\"inductor\",\"entry\":" + entry_json + device_fields(device),
                 "Inductor " + entry_json).at("plan");
}

CompiledTileLangModule TritonCompileSidecar::compile_tilelang(const std::string& entry_json,
                                                              const CompileDevice& device) {
  const json::Value reply = request(
      "\"type\":\"tilelang\",\"entry\":" + entry_json + device_fields(device),
      "TileLang " + entry_json);
  const auto& fields = reply.object();
  CompiledTileLangModule compiled;
  if (const auto cubin = fields.find("cubin"); cubin != fields.end()) {
    compiled.cubin = cubin->second.string();
    compiled.symbol = fields.at("symbol").string();
    compiled.threads = static_cast<std::uint32_t>(fields.at("threads").integer());
    compiled.shared = static_cast<std::uint32_t>(fields.at("shared").integer());
  } else {
    compiled.library = fields.at("library").string();
    compiled.tvm_runtime = fields.at("tvm_runtime").string();
  }
  compiled.cached = fields.at("cached").boolean();
  compiled.seconds = fields.at("seconds").number();
  return compiled;
}

json::Value TritonCompileSidecar::compile_humming(const std::string& entry_json,
                                                const CompileDevice& device) {
  return request("\"type\":\"humming\",\"entry\":" + entry_json + device_fields(device),
                 "humming " + entry_json).at("plan");
}

CompiledDeepGemmKernel TritonCompileSidecar::compile_deep_gemm(const std::string& entry_json) {
  const json::Value reply = request(
      "\"type\":\"deep_gemm\",\"entry\":" + entry_json, "DeepGEMM " + entry_json);
  const auto& fields = reply.object();
  CompiledDeepGemmKernel compiled;
  compiled.cubin = fields.at("cubin").string();
  compiled.symbol = fields.at("symbol").string();
  compiled.cached = fields.at("cached").boolean();
  compiled.seconds = fields.at("seconds").number();
  return compiled;
}

CompiledTritonKernel TritonCompileSidecar::compile(const std::string& kernel,
                                                   const std::string& key) {
  const json::Value reply = request("\"kernel\":" + json_string(kernel) + ",\"key\":" +
                                        json_string(key),
                                    "Triton " + kernel + " for key " + key);
  const auto& fields = reply.object();
  CompiledTritonKernel compiled;
  compiled.cubin_path = fields.at("cubin").string();
  compiled.symbol = fields.at("symbol").string();
  compiled.threads_per_block = static_cast<std::uint32_t>(fields.at("num_warps").integer() * 32);
  compiled.dynamic_shared_bytes = static_cast<std::uint32_t>(fields.at("shared").integer());
  compiled.launch_pdl = fields.at("launch_pdl").boolean();
  compiled.cluster_size = static_cast<std::uint32_t>(fields.at("cluster_size").integer());
  compiled.cached = fields.at("cached").boolean();
  compiled.seconds = fields.at("seconds").number();
  return compiled;
}

}  // namespace qvac_grid
