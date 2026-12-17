#include "qvac_grid/mem_cache/host_pool_payload.h"
#include "qvac_grid/utils/json.h"
#include <ATen/Parallel.h>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
using I = std::int64_t;
at::ScalarType dtype(const std::string& name) {
  if (name == "uint8") return at::kByte;
  if (name == "float32") return at::kFloat;
  if (name == "bfloat16") return at::kBFloat16;
  if (name == "float16") return at::kHalf;
  if (name == "int64") return at::kLong;
  throw std::invalid_argument("test dtype");
}
std::vector<I> ints(const json::Value& v) {
  std::vector<I> r;
  for (const auto& x : v.array()) r.push_back(x.integer());
  return r;
}
template<class Range> void write_ints(std::ostream& out, const Range& values) {
  out << '[';
  bool first = true;
  for (auto x : values) { out << (first ? "" : ",") << +x; first = false; }
  out << ']';
}
void write_tensor(std::ostream& out, const at::Tensor& tensor) {
  auto b = tensor.contiguous().view(at::kByte).reshape({-1});
  out << "{\"shape\":"; write_ints(out, tensor.sizes());
  out << ",\"bytes\":";
  write_ints(out, std::span<const std::uint8_t>(b.data_ptr<std::uint8_t>(), b.numel()));
  out << '}';
}
at::Tensor make_tensor(const json::Value& spec) {
  return at::zeros(ints(spec.at("shape")), at::TensorOptions().dtype(dtype(spec.at("dtype").string())));
}
MambaStateBufferInfo make_info(const json::Value& v) {
  MambaStateBufferInfo r{make_tensor(v.at("temporal")), {}, {}};
  for (const auto& x : v.at("conv").array()) r.conv.push_back(make_tensor(x));
  for (const auto& x : v.at("extra").array()) r.extra_checkpoint_buffers.push_back(make_tensor(x));
  return r;
}
template<class Pool> void exercise(Pool& pool, const json::Value& op,
    std::ostringstream& out, const std::vector<at::Tensor>& allocated) {
  out << "{\"size\":" << pool.get_size_per_token() << ",\"ksize\":" << pool.get_ksize_per_token();
  if constexpr (!std::is_same_v<Pool, MHATokenToKVPoolHost>) {
    out << ",\"mapping_lengths\":"; write_ints(out, pool.get_mapping_lengths());
  }
  out << ",\"buffers\":[";
  auto buffers = pool.get_hybrid_pool_buffer();
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    out << (i ? "," : ""); write_tensor(out, buffers[i]);
  }
  out << "],\"dummy\":"; write_tensor(out, pool.get_dummy_flat_data_page());
  out << ",\"actions\":[";
  bool first = true;
  for (const auto& a : op.at("actions").array()) {
    if (!first) out << ',';
    first = false;
    std::ostringstream item;
    try {
      auto kind = a.at("op").string();
      if (kind == "get") write_tensor(item, pool.get_data_page(a.at("i").integer(), a.at("flat").boolean()));
      else if (kind == "set") {
        auto values = ints(a.at("bytes"));
        auto t = at::empty({static_cast<I>(values.size())}, at::TensorOptions().dtype(at::kByte));
        for (std::size_t i = 0; i < values.size(); ++i) t.data_ptr<std::uint8_t>()[i] = values[i];
        // MHA pages have the logical dtype; Mamba pages are raw bytes.
        pool.set_from_flat_data_page(a.at("i").integer(), t.view(dtype(a.at("dtype").string())));
        item << "null";
      } else if (kind == "meta" || kind == "split") {
        auto indices = ints(a.at("indices"));
        auto meta = [&] {
          if constexpr (std::is_same_v<Pool, MHATokenToKVPoolHost>)
            if (kind == "split") return pool.get_split_heads_page_buffer_meta(indices, a.at("factor").integer());
          return pool.get_page_buffer_meta(indices);
        }();
        item << '[';
        for (std::size_t i = 0; i < meta.pointers.size(); ++i) {
          bool found = false;
          for (std::size_t j = 0; j < allocated.size(); ++j) {
            auto base = reinterpret_cast<std::uintptr_t>(allocated[j].data_ptr());
            auto end = base + allocated[j].nbytes();
            if (meta.pointers[i] >= base && meta.pointers[i] < end) {
              item << (i ? "," : "") << '[' << j << ',' << meta.pointers[i] - base << ',' << meta.lengths[i] << ']';
              found = true; break;
            }
          }
          if (!found) throw std::runtime_error("unowned metadata pointer");
        }
        item << ']';
      } else if (kind == "aligned") item << (pool.is_stride_page_aligned(a.at("n").integer()) ? "true" : "false");
      else if (kind == "clear") { pool.clear(); item << "null"; }
      else if (kind == "available") item << pool.available_size();
      else if (kind == "alloc") { pool.alloc(a.at("n").integer()); item << "null"; }
      else if (kind == "free") {
        pool.free(std::make_shared<const std::vector<I>>(ints(a.at("indices"))));
        item << "null";
      }
      else throw std::invalid_argument("test action");
      out << item.str();
    } catch (const std::exception&) { out << "\"error\""; }
  }
  out << "],\"final\":[";
  for (I i = 0; i < pool.logical_size(); i += pool.logical_page_size()) {
    out << (i ? "," : ""); write_tensor(out, pool.get_data_page(i));
  }
  out << "]}";
}
int main() {
  at::set_num_threads(1);
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      auto op = json::parse(line);
      std::vector<at::Tensor> allocated;
      std::vector<I> granularity;
      HostTensorAllocator allocator = [&](at::IntArrayRef dims, at::ScalarType type, std::optional<I> gran) {
        auto t = at::empty(dims, at::TensorOptions().dtype(type));
        auto bytes = t.view(at::kByte).reshape({-1});
        for (I i = 0; i < bytes.numel(); ++i)
          bytes.data_ptr<std::uint8_t>()[i] = (i * 17 + allocated.size() * 31) % 256;
        allocated.push_back(t); granularity.push_back(gran.value_or(-1));
        return t;
      };
      std::ostringstream result;
      if (op.at("kind").string() == "mamba") {
        std::vector<MambaStateBufferInfo> drafts;
        for (const auto& d : op.at("drafts").array()) drafts.push_back(make_info(d));
        MambaPoolHost pool(op.at("size").integer(), make_info(op.at("info")),
                           op.at("layout").string(), allocator, std::move(drafts));
        exercise(pool, op, result, allocated);
      } else if (op.at("kind").string() == "state") {
        std::vector<StateBufferInfo> infos;
        for (const auto& info : op.at("states").array())
          infos.push_back({make_tensor(info.at("pages")), info.at("ring").integer(),
                           dtype(info.at("dtype").string())});
        StateHostPool pool(op.at("size").integer() / op.at("page").integer(),
            op.at("page").integer(), std::move(infos), op.at("layout").string(), allocator);
        exercise(pool, op, result, allocated);
      } else if (op.at("kind").string() == "paged") {
        const auto& g = op.at("geometry");
        PagedHostPool pool(op.at("size").integer() / op.at("page").integer(),
            op.at("page").integer(), {g.at("layers").integer(), g.at("bytes").integer()},
            op.at("layout").string(), allocator);
        exercise(pool, op, result, allocated);
      } else if (op.at("kind").string() == "mla") {
        const auto& g = op.at("geometry");
        MLATokenToKVPoolHost pool(op.at("size").integer(), op.at("page").integer(),
            {g.at("layers").integer(), g.at("dim").integer(), dtype(g.at("dtype").string())},
            op.at("layout").string(), allocator, op.at("dcp").integer());
        exercise(pool, op, result, allocated);
      } else if (op.at("kind").string() == "index") {
        const auto& g = op.at("geometry");
        IndexKeyBufferInfo info;
        info.page_size = g.at("page").integer();
        info.compress_ratio = g.at("ratio").integer();
        info.key_layout = static_cast<IndexKeyLayout>(g.at("layout").integer());
        if (!g.at("kernel_page").is_null()) info.kernel_page_size = g.at("kernel_page").integer();
        auto shape = ints(g.at("shape"));
        for (I i = 0; i < g.at("layers").integer(); ++i)
          info.buffers.push_back(at::empty(shape, at::TensorOptions().dtype(dtype(g.at("dtype").string()))));
        auto geometry = index_host_geometry(info, op.at("page").integer());
        DSAIndexerPoolHost pool(op.at("size").integer(), op.at("page").integer(),
            geometry, op.at("layout").string(), allocator, op.at("dcp").integer());
        exercise(pool, op, result, allocated);
      } else {
        const auto& g = op.at("geometry");
        MHATokenToKVPoolHost pool(op.at("size").integer(), op.at("page").integer(),
            {g.at("layers").integer(), g.at("heads").integer(), g.at("dim").integer(),
             dtype(g.at("dtype").string()), g.at("groups").integer()}, op.at("layout").string(), allocator);
        exercise(pool, op, result, allocated);
      }
      std::cout << "{\"result\":" << result.str() << ",\"granularity\":";
      write_ints(std::cout, granularity); std::cout << "}\n";
    } catch (const std::exception&) { std::cout << "\"error\"\n"; }
  }
}
