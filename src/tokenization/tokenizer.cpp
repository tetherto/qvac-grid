#include "qvac_grid/tokenization/tokenizer.h"

#include "qvac_grid/utils/json.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <atomic>
#include <queue>
#include <stdexcept>
#include <string>
#include <functional>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <unictype.h>
#include <uninorm.h>
#include <unistr.h>

namespace qvac_grid {
namespace {

std::string read_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error("Could not open " + path.string());
  }
  const std::streamsize size = input.tellg();
  if (size < 0) {
    throw std::runtime_error("Could not determine size of " + path.string());
  }
  std::string result(static_cast<std::size_t>(size), '\0');
  input.seekg(0);
  if (size != 0 && !input.read(result.data(), size)) {
    throw std::runtime_error("Could not read " + path.string());
  }
  return result;
}

void append_utf8(std::string& output, std::uint32_t codepoint) {
  if (codepoint <= 0x7fU) {
    output.push_back(static_cast<char>(codepoint));
  } else if (codepoint <= 0x7ffU) {
    output.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
    output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
  } else if (codepoint <= 0xffffU) {
    output.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
    output.push_back(
        static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
    output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
  } else {
    output.push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
    output.push_back(
        static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3fU)));
    output.push_back(
        static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
    output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
  }
}

struct Codepoint {
  std::uint32_t value;
  std::size_t begin;
  std::size_t end;
};

std::vector<Codepoint> decode_utf8(std::string_view input) {
  std::vector<Codepoint> result;
  for (std::size_t offset = 0; offset < input.size();) {
    std::uint32_t value = 0;
    const int length = u8_mbtouc(
        &value, reinterpret_cast<const unsigned char*>(input.data() + offset),
        input.size() - offset);
    if (length <= 0 || static_cast<std::size_t>(length) > input.size() - offset) {
      throw std::runtime_error("Tokenizer input contains invalid UTF-8");
    }
    result.push_back({value, offset, offset + static_cast<std::size_t>(length)});
    offset += static_cast<std::size_t>(length);
  }
  return result;
}

std::string normalize_nfc(std::string_view input) {
  if (input.empty()) {
    return {};
  }
  std::size_t output_size = 0;
  unsigned char* output = u8_normalize(
      &uninorm_nfc, reinterpret_cast<const unsigned char*>(input.data()),
      input.size(), nullptr, &output_size);
  if (output == nullptr) {
    throw std::runtime_error("NFC normalization failed");
  }
  std::string result(reinterpret_cast<char*>(output), output_size);
  std::free(output);
  return result;
}

bool is_letter(std::uint32_t value) {
  return uc_is_general_category(value, UC_CATEGORY_L) != 0;
}
bool is_mark(std::uint32_t value) {
  return uc_is_general_category(value, UC_CATEGORY_M) != 0;
}
bool is_number(std::uint32_t value) {
  return uc_is_general_category(value, UC_CATEGORY_N) != 0;
}
bool is_space(std::uint32_t value) {
  return uc_is_property_white_space(value) != 0;
}
bool is_newline(std::uint32_t value) {
  return value == '\r' || value == '\n';
}
bool is_cjk_split_codepoint(std::uint32_t value) {
  return (value >= 0x4e00 && value <= 0x9fa5) ||
         (value >= 0x3040 && value <= 0x309f) ||
         (value >= 0x30a0 && value <= 0x30ff);
}
bool is_ascii_letter(std::uint32_t value) {
  return (value >= 'A' && value <= 'Z') ||
         (value >= 'a' && value <= 'z');
}
bool is_ascii_punctuation(std::uint32_t value) {
  return value >= '!' && value <= '~' &&
         !is_ascii_letter(value) &&
         !(value >= '0' && value <= '9');
}

std::size_t contraction_length(const std::vector<Codepoint>& text,
                               std::size_t position) {
  if (text[position].value != '\'') {
    return 0;
  }
  constexpr std::string_view suffixes[] = {"re", "ve", "ll", "s",
                                            "t",  "m",  "d"};
  for (const std::string_view suffix : suffixes) {
    if (position + 1 + suffix.size() > text.size()) {
      continue;
    }
    bool matches = true;
    for (std::size_t index = 0; index < suffix.size(); ++index) {
      const std::uint32_t value = text[position + 1 + index].value;
      if (value > 0x7fU ||
          static_cast<char>(std::tolower(static_cast<unsigned char>(value))) !=
              suffix[index]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      return 1 + suffix.size();
    }
  }
  return 0;
}

std::vector<std::string_view> pretokenize(
    std::string_view input, bool cjk_digit_split, bool grouped_digits) {
  const std::vector<Codepoint> text = decode_utf8(input);
  // The checkpoint's split regex decides whether marks belong to words.
  const auto word = [grouped_digits](std::uint32_t value) {
    return is_letter(value) || (!grouped_digits && is_mark(value));
  };
  std::vector<std::string_view> result;
  std::size_t position = 0;
  while (position < text.size()) {
    const std::size_t begin = position;
    if (const std::size_t count = cjk_digit_split
                                      ? 0
                                      : contraction_length(text, position);
        count != 0) {
      position += count;
    } else if (cjk_digit_split && is_cjk_split_codepoint(text[position].value)) {
      do {
        ++position;
      } while (position < text.size() &&
               is_cjk_split_codepoint(text[position].value));
    } else if (word(text[position].value)) {
      do {
        ++position;
      } while (position < text.size() &&
               word(text[position].value) &&
               (!cjk_digit_split ||
                !is_cjk_split_codepoint(text[position].value)));
    } else if (!is_newline(text[position].value) &&
               !is_letter(text[position].value) &&
               !is_number(text[position].value) && position + 1 < text.size() &&
               word(text[position + 1].value) &&
               (!cjk_digit_split ||
                ((!is_cjk_split_codepoint(text[position + 1].value)) &&
                 ((!is_ascii_punctuation(text[position].value) &&
                   !uc_is_general_category(text[position].value,
                                           UC_CATEGORY_P) &&
                   !uc_is_general_category(text[position].value,
                                           UC_CATEGORY_S)) ||
                  (is_ascii_punctuation(text[position].value) &&
                   is_ascii_letter(text[position + 1].value)))))) {
      ++position;
      while (position < text.size() &&
             word(text[position].value) &&
             (!cjk_digit_split ||
              !is_cjk_split_codepoint(text[position].value))) {
        ++position;
      }
    } else if (is_number(text[position].value)) {
      ++position;
      if (cjk_digit_split || grouped_digits)
        while (position < text.size() && position - begin < 3 &&
               is_number(text[position].value))
          ++position;
    } else {
      std::size_t punctuation_start = position;
      if (text[position].value == ' ' && position + 1 < text.size() &&
          !is_space(text[position + 1].value) &&
          !word(text[position + 1].value) &&
          !is_number(text[position + 1].value)) {
        ++position;
      }
      while (position < text.size() && !is_space(text[position].value) &&
             !word(text[position].value) &&
             !is_number(text[position].value)) {
        ++position;
      }
      if (position != punctuation_start &&
          !(position == punctuation_start + 1 &&
            text[punctuation_start].value == ' ')) {
        while (position < text.size() && is_newline(text[position].value)) {
          ++position;
        }
      } else {
        position = begin;
        std::size_t space_end = position;
        std::size_t last_newline_end = position;
        while (space_end < text.size() && is_space(text[space_end].value)) {
          ++space_end;
          if (is_newline(text[space_end - 1].value)) {
            last_newline_end = space_end;
          }
        }
        if (last_newline_end != position) {
          position = last_newline_end;
        } else if (space_end != text.size() &&
                   !(cjk_digit_split &&
                     (is_number(text[space_end].value) ||
                      is_cjk_split_codepoint(text[space_end].value))) &&
                   space_end - position > 1) {
          // `\s+(?!\S)` greedily consumes all but the final whitespace when a
          // non-whitespace character follows. That last space can then become
          // the optional prefix of the word/punctuation alternatives.
          position = space_end - 1;
        } else {
          // Trailing whitespace and a single inter-token space are consumed by
          // the final two regex alternatives respectively.
          position = space_end;
        }
      }
    }
    if (position <= begin) {
      throw std::runtime_error("Tokenizer pre-tokenizer made no progress");
    }
    const std::size_t byte_begin = text[begin].begin;
    const std::size_t byte_end = text[position - 1].end;
    result.emplace_back(input.data() + byte_begin, byte_end - byte_begin);
  }
  return result;
}

std::uint64_t pair_key(std::uint32_t left, std::uint32_t right) {
  return (static_cast<std::uint64_t>(left) << 32U) | right;
}

// tokenizers models/bpe: a merge maps an ID pair to its rank and the merged
// token's ID.
struct BpeMerge {
  std::uint32_t rank;
  std::uint32_t new_id;
};

// tokenizers utils/cache.rs: BPE caches words shorter than MAX_LENGTH bytes,
// up to DEFAULT_CACHE_CAPACITY entries. One cache per thread and tokenizer:
// concurrent requests encode in parallel instead of contending on a shared
// cache (a shared, locked cache made 64 parallel 64K-token prompts slower
// than encoding them one after another).
constexpr std::size_t kBpeCacheMaxLength = 256;
constexpr std::size_t kBpeCacheCapacity = 10'000;

struct AddedToken {
  std::uint32_t id;
  std::string content;
  bool special;
};

}  // namespace

struct Tokenizer::Impl {
  explicit Impl(const std::filesystem::path& model_directory) : directory(model_directory) {
    backend_json = read_file(model_directory / "tokenizer.json");
    const json::Value root = json::parse(backend_json);
    if (const auto found = root.object().find("post_processor"); found != root.object().end())
      post_processor = found->second;
    const auto& model = root.at("model");
    if (model.at("type").string() != "BPE") {
      throw std::runtime_error("Only the checkpoint's BPE tokenizer is supported");
    }
    if (const auto flag = model.object().find("ignore_merges"); flag != model.object().end())
      ignore_merges = flag->second.boolean();
    const auto &pretokenizers =
        root.at("pre_tokenizer").at("pretokenizers").array();
    if (pretokenizers.size() == 4 &&
        pretokenizers[0].at("pattern").at("Regex").string() ==
            "\\p{N}{1,3}" &&
        pretokenizers[1].at("pattern").at("Regex").string().find(
            "[一-龥") == 0) {
      cjk_digit_split = true;
      const auto &normalizer = root.at("normalizer");
      if (normalizer.at("type").string() != "Sequence" ||
          !normalizer.at("normalizers").array().empty())
        throw std::runtime_error("Unsupported normalizer for the CJK/digit pre-tokenizer");
      normalize_input = false;
    } else if (pretokenizers.size() == 2 &&
               pretokenizers[0].at("pattern").at("Regex").string() ==
                   R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)" &&
               pretokenizers[0].at("behavior").string() == "Isolated" &&
               !pretokenizers[0].at("invert").boolean() &&
               pretokenizers[1].at("type").string() == "ByteLevel" &&
               !pretokenizers[1].at("add_prefix_space").boolean() &&
               !pretokenizers[1].at("use_regex").boolean()) {
      grouped_digits = true;
      const auto& normalizer = root.at("normalizer");
      normalize_input = !normalizer.is_null();
      if (normalize_input && normalizer.at("type").string() != "NFC")
        throw std::runtime_error("Unsupported normalizer for the grouped-digit pre-tokenizer");
    } else if (pretokenizers.size() != 2 ||
               pretokenizers[0].at("pattern").at("Regex").string().find(
                   "\\p{N}|") == std::string::npos) {
      throw std::runtime_error("Unsupported checkpoint pre-tokenizer layout");
    }

    const auto& vocabulary = model.at("vocab").object();
    vocabulary_by_token.reserve(vocabulary.size());
    std::uint32_t largest_id = 0;
    for (const auto& [token, value] : vocabulary) {
      const std::int64_t integer_id = value.integer();
      if (integer_id < 0 ||
          integer_id > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("Invalid tokenizer vocabulary ID");
      }
      const auto id = static_cast<std::uint32_t>(integer_id);
      vocabulary_by_token.emplace(token, id);
      largest_id = std::max(largest_id, id);
    }

    for (const auto& item : root.at("added_tokens").array()) {
      const std::int64_t integer_id = item.at("id").integer();
      if (integer_id < 0 ||
          integer_id > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("Invalid added-token ID");
      }
      AddedToken added{static_cast<std::uint32_t>(integer_id),
                       item.at("content").string(),
                       item.at("special").boolean()};
      largest_id = std::max(largest_id, added.id);
      added_tokens.push_back(std::move(added));
    }
    std::sort(added_tokens.begin(), added_tokens.end(),
              [](const AddedToken& left, const AddedToken& right) {
                return left.content.size() > right.content.size();
              });

    token_by_id.resize(static_cast<std::size_t>(largest_id) + 1);
    is_added.resize(token_by_id.size(), false);
    is_special.resize(token_by_id.size(), false);
    for (const auto& [token, id] : vocabulary_by_token) {
      token_by_id[id] = token;
    }
    for (const AddedToken& added : added_tokens) {
      token_by_id[added.id] = added.content;
      is_added[added.id] = true;
      is_special[added.id] = added.special;
    }

    const auto& merges = model.at("merges").array();
    if (merges.size() > std::numeric_limits<std::uint32_t>::max())
      throw std::runtime_error("Too many BPE merges");
    merge_map.reserve(merges.size());
    // tokenizers BPE builder: every merge's parts and result must be in the
    // vocabulary (MergeTokenOutOfVocabulary otherwise); a repeated pair
    // keeps its last rank (the map is collected in order).
    const auto vocabulary_id = [&](const std::string& token) {
      const auto found = vocabulary_by_token.find(token);
      if (found == vocabulary_by_token.end())
        throw std::runtime_error("BPE merge token absent from vocabulary: " + token);
      return found->second;
    };
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
      // tokenizers accepts both its legacy "left right" spelling and the
      // current two-element JSON array. Neither layout depends on a model.
      std::string left;
      std::string right;
      if (merges[rank].is_array()) {
        const auto& pair = merges[rank].array();
        if (pair.size() != 2) throw std::runtime_error("Invalid BPE merge pair");
        left = pair[0].string();
        right = pair[1].string();
      } else {
        const std::string& merge = merges[rank].string();
        const std::size_t separator = merge.find(' ');
        if (separator == std::string::npos) {
          throw std::runtime_error("Invalid BPE merge entry");
        }
        left = merge.substr(0, separator);
        right = merge.substr(separator + 1);
      }
      merge_map.insert_or_assign(
          pair_key(vocabulary_id(left), vocabulary_id(right)),
          BpeMerge{static_cast<std::uint32_t>(rank), vocabulary_id(left + right)});
    }

    std::vector<bool> directly_mapped(256, false);
    auto map_range = [&](int first, int last) {
      for (int value = first; value <= last; ++value) {
        byte_to_codepoint[value] = static_cast<std::uint32_t>(value);
        directly_mapped[value] = true;
      }
    };
    map_range('!', '~');
    map_range(0xa1, 0xac);
    map_range(0xae, 0xff);
    std::uint32_t extension = 0;
    std::fill(std::begin(byte_symbol_id), std::end(byte_symbol_id), -1);
    for (std::size_t value = 0; value < 256; ++value) {
      if (!directly_mapped[value]) {
        byte_to_codepoint[value] = 256U + extension++;
      }
      codepoint_to_byte.emplace(byte_to_codepoint[value],
                                static_cast<unsigned char>(value));
      std::string symbol;
      append_utf8(symbol, byte_to_codepoint[value]);
      if (const auto found = vocabulary_by_token.find(symbol);
          found != vocabulary_by_token.end())
        byte_symbol_id[value] = found->second;
    }
  }

  const BpeMerge* find_merge(std::uint32_t left, std::uint32_t right) const {
    const auto found = merge_map.find(pair_key(left, right));
    return found == merge_map.end() ? nullptr : &found->second;
  }

  void cache_word(std::string_view piece, const std::vector<std::uint32_t>& ids) const {
    if (piece.size() >= kBpeCacheMaxLength) return;
    auto& cache = local_cache();
    if (cache.size() < kBpeCacheCapacity) cache.emplace(std::string(piece), ids);
  }

  // tokenizers models/bpe/word.rs Word::merge_all: the piece's symbols form a
  // linked list and candidate merges wait in a min-heap ordered by (rank,
  // position). A popped candidate is stale when its left symbol was merged
  // away, has no right neighbour, or its pair no longer merges into the
  // candidate's token. Each merge pushes the two pairs it forms.
  std::vector<std::uint32_t> encode_piece(std::string_view piece) const {
    if (piece.size() < kBpeCacheMaxLength) {
      auto& cache = local_cache();
      const auto cached = cache.find(piece);
      if (cached != cache.end()) return cached->second;
    }
    if (ignore_merges) {
      std::string token;
      token.reserve(piece.size() * 2);
      for (const unsigned char byte : piece) append_utf8(token, byte_to_codepoint[byte]);
      if (const auto found = vocabulary_by_token.find(token); found != vocabulary_by_token.end()) {
        std::vector<std::uint32_t> ids{found->second};
        cache_word(piece, ids);
        return ids;
      }
    }

    struct Symbol {
      std::uint32_t id;
      std::int64_t prev;
      std::int64_t next;
      bool removed;
    };
    const auto count = static_cast<std::int64_t>(piece.size());
    std::vector<Symbol> symbols;
    symbols.reserve(piece.size());
    for (std::int64_t index = 0; index < count; ++index) {
      const std::int64_t id = byte_symbol_id[static_cast<unsigned char>(piece[index])];
      if (id < 0) {
        throw std::runtime_error("BPE produced a token absent from vocabulary");
      }
      symbols.push_back({static_cast<std::uint32_t>(id), index - 1,
                         index + 1 < count ? index + 1 : -1, false});
    }

    struct Candidate {
      std::uint32_t rank;
      std::int64_t position;
      std::uint32_t new_id;
    };
    const auto later = [](const Candidate& left, const Candidate& right) {
      return left.rank != right.rank ? left.rank > right.rank
                                     : left.position > right.position;
    };
    std::vector<Candidate> storage;
    storage.reserve(piece.size());
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)> queue(
        later, std::move(storage));
    for (std::int64_t index = 0; index + 1 < count; ++index)
      if (const BpeMerge* merge = find_merge(symbols[index].id, symbols[index + 1].id))
        queue.push({merge->rank, index, merge->new_id});
    while (!queue.empty()) {
      const Candidate top = queue.top();
      queue.pop();
      Symbol& left = symbols[top.position];
      if (left.removed || left.next < 0) continue;
      const std::int64_t next_position = left.next;
      const Symbol right = symbols[next_position];
      const BpeMerge* current = find_merge(left.id, right.id);
      if (current == nullptr || current->new_id != top.new_id) continue;
      left.id = top.new_id;
      left.next = right.next;
      symbols[next_position].removed = true;
      if (right.next >= 0) symbols[right.next].prev = top.position;
      if (left.prev >= 0)
        if (const BpeMerge* merge = find_merge(symbols[left.prev].id, left.id))
          queue.push({merge->rank, left.prev, merge->new_id});
      if (left.next >= 0)
        if (const BpeMerge* merge = find_merge(left.id, symbols[left.next].id))
          queue.push({merge->rank, top.position, merge->new_id});
    }

    std::vector<std::uint32_t> ids;
    for (const Symbol& symbol : symbols)
      if (!symbol.removed) ids.push_back(symbol.id);
    cache_word(piece, ids);
    return ids;
  }

  void encode_regular(std::string_view input,
                      std::vector<std::uint32_t>& output) const {
    const std::string normalized = normalize_input
                                       ? normalize_nfc(input)
                                       : std::string(input);
    for (const std::string_view piece :
         pretokenize(normalized, cjk_digit_split, grouped_digits)) {
      std::vector<std::uint32_t> ids = encode_piece(piece);
      output.insert(output.end(), ids.begin(), ids.end());
    }
  }

  std::string backend_json;
  std::filesystem::path directory;
  std::unordered_map<std::string, std::string> special_token_overrides;
  json::Value post_processor;
  bool cjk_digit_split = false;
  bool grouped_digits = false;
  bool normalize_input = true;
  bool ignore_merges = false;
  std::unordered_map<std::string, std::uint32_t> vocabulary_by_token;
  std::vector<std::string> token_by_id;
  std::vector<bool> is_added;
  std::vector<bool> is_special;
  std::vector<AddedToken> added_tokens;
  std::unordered_map<std::uint64_t, BpeMerge> merge_map;
  std::uint32_t byte_to_codepoint[256]{};
  // The vocabulary ID of each byte's symbol; -1 when absent.
  std::int64_t byte_symbol_id[256]{};
  std::unordered_map<std::uint32_t, unsigned char> codepoint_to_byte;
  struct PieceHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view piece) const noexcept {
      return std::hash<std::string_view>{}(piece);
    }
  };
  using Cache = std::unordered_map<std::string, std::vector<std::uint32_t>, PieceHash, std::equal_to<>>;
  // Thread-local, keyed by this tokenizer's instance (never reused, unlike
  // its address): a thread switching tokenizers starts that cache afresh.
  Cache& local_cache() const {
    thread_local struct {
      std::uint64_t instance = 0;
      Cache cache;
    } local;
    if (local.instance != instance) {
      local.cache.clear();
      local.instance = instance;
    }
    return local.cache;
  }
  const std::uint64_t instance = [] {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
  }();
};

Tokenizer::Tokenizer(const std::filesystem::path& model_directory)
    : impl_(std::make_unique<Impl>(model_directory)) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::vector<std::uint32_t> Tokenizer::encode(std::string_view text) const {
  std::vector<std::uint32_t> result;
  std::size_t position = 0;
  while (position < text.size()) {
    std::size_t next_position = text.size();
    const AddedToken* match = nullptr;
    for (const AddedToken& added : impl_->added_tokens) {
      const std::size_t candidate = text.find(added.content, position);
      if (candidate < next_position ||
          (candidate == next_position && match != nullptr &&
           added.content.size() > match->content.size())) {
        next_position = candidate;
        match = &added;
      }
    }
    if (match == nullptr) {
      impl_->encode_regular(text.substr(position), result);
      break;
    }
    if (next_position != position) {
      impl_->encode_regular(text.substr(position, next_position - position),
                            result);
    }
    result.push_back(match->id);
    position = next_position + match->content.size();
  }
  return result;
}

std::vector<std::uint32_t> Tokenizer::encode_plain(std::string_view text) const {
  std::vector<std::uint32_t> result;
  if (!text.empty()) impl_->encode_regular(text, result);
  return result;
}

std::vector<std::uint32_t> Tokenizer::encode(std::string_view text,
                                           bool add_special_tokens) const {
  auto ids = encode(text);
  if (!add_special_tokens) return ids;
  if (impl_->post_processor.is_null()) return ids;
  const auto apply = [&](const auto& self, const json::Value& processor) -> void {
    const auto& type = processor.at("type").string();
    if (type == "ByteLevel") return;
    if (type == "Sequence") {
      for (const auto& child : processor.at("processors").array()) self(self, child);
      return;
    }
    std::vector<std::uint32_t> output;
    if (type == "TemplateProcessing") {
      const auto& specials = processor.at("special_tokens").object();
      for (const auto& piece : processor.at("single").array()) {
        if (const auto sequence = piece.object().find("Sequence");
            sequence != piece.object().end()) {
          if (sequence->second.at("id").string() != "A")
            throw std::invalid_argument("Unsupported single-sequence tokenizer template");
          output.insert(output.end(), ids.begin(), ids.end());
        } else {
          const auto& name = piece.at("SpecialToken").at("id").string();
          for (const auto& id : specials.at(name).at("ids").array())
            output.push_back(static_cast<std::uint32_t>(id.integer()));
        }
      }
    } else if (type == "BertProcessing" || type == "RobertaProcessing") {
      output.push_back(static_cast<std::uint32_t>(processor.at("cls").array().at(1).integer()));
      output.insert(output.end(), ids.begin(), ids.end());
      output.push_back(static_cast<std::uint32_t>(processor.at("sep").array().at(1).integer()));
    } else {
      throw std::invalid_argument("Unsupported tokenizer post_processor: " + type);
    }
    ids = std::move(output);
  };
  apply(apply, impl_->post_processor);
  return ids;
}

std::optional<std::uint32_t> Tokenizer::added_token_id(std::string_view content) const {
  for (const AddedToken& added : impl_->added_tokens)
    if (added.content == content) return added.id;
  return std::nullopt;
}

std::optional<std::uint32_t> Tokenizer::token_id(std::string_view content) const {
  if (auto added = added_token_id(content)) return added;
  const auto found = impl_->vocabulary_by_token.find(std::string(content));
  return found == impl_->vocabulary_by_token.end()
      ? std::nullopt : std::optional(found->second);
}

std::optional<std::string> Tokenizer::special_token(std::string_view role) const {
  if (auto found = impl_->special_token_overrides.find(std::string(role));
      found != impl_->special_token_overrides.end()) return found->second;
  // HF persists role metadata outside tokenizer.json. Read lazily so ordinary
  // tokenizer construction and feature-off callers retain their existing path.
  const auto config_path = impl_->directory / "tokenizer_config.json";
  const auto config = std::filesystem::exists(config_path)
      ? json::parse(read_file(config_path)).object() : json::Value::Object{};
  // Current HF serialization ignores the legacy map when the config carries
  // added_tokens_decoder. Older checkpoints let the legacy map override it.
  if (!config.contains("added_tokens_decoder")) {
    const auto path = impl_->directory / "special_tokens_map.json";
    if (std::filesystem::exists(path)) {
      const auto legacy = json::parse(read_file(path));
      const auto found = legacy.object().find(std::string(role));
      if (found != legacy.object().end() && !found->second.is_null())
        return found->second.is_string() ? found->second.string() : found->second.at("content").string();
    }
  }
  const auto found = config.find(std::string(role));
  if (found != config.end() && !found->second.is_null())
    return found->second.is_string() ? found->second.string() : found->second.at("content").string();
  return std::nullopt;
}

std::optional<std::uint32_t> Tokenizer::special_token_id(std::string_view role) const {
  const auto token = special_token(role);
  if (!token) return std::nullopt;
  if (auto id = token_id(*token)) return id;
  if (auto unknown = special_token("unk_token")) return token_id(*unknown);
  return std::nullopt;
}

std::uint32_t Tokenizer::set_special_token(std::string_view role, std::string_view content) {
  if (content.empty()) throw std::invalid_argument("special token must not be empty");
  auto existing = token_id(content);
  if (!existing && impl_->token_by_id.size() > std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error("tokenizer vocabulary exceeds uint32 IDs");
  const auto id = existing.value_or(static_cast<std::uint32_t>(impl_->token_by_id.size()));
  auto root = json::parse(impl_->backend_json).object();
  auto added = root.at("added_tokens").array();
  bool recorded = false;
  for (auto& item : added) {
    if (item.at("content").string() != content) continue;
    auto fields = item.object();
    fields["special"] = json::Value(true);
    // HF's mask-token AddedToken defaults, including non-normalized matching.
    fields["normalized"] = json::Value(false);
    item = json::Value(std::move(fields));
    recorded = true;
  }
  if (!recorded) added.emplace_back(json::Value::Object{
      {"id", json::Value(static_cast<std::int64_t>(id))},
      {"content", json::Value(std::string(content))}, {"special", json::Value(true)},
      {"single_word", json::Value(false)}, {"lstrip", json::Value(false)},
      {"rstrip", json::Value(false)}, {"normalized", json::Value(false)}});
  std::sort(added.begin(), added.end(), [](const json::Value& a, const json::Value& b) {
    return a.at("id").integer() < b.at("id").integer();
  });
  root["added_tokens"] = json::Value(std::move(added));
  const auto updated_json = http_json::serialize_json(json::Value(std::move(root)));
  impl_->token_by_id.resize(std::max(impl_->token_by_id.size(), std::size_t(id) + 1));
  impl_->is_added.resize(impl_->token_by_id.size(), false);
  impl_->is_special.resize(impl_->token_by_id.size(), false);
  impl_->token_by_id[id] = content;
  impl_->is_added[id] = impl_->is_special[id] = true;
  auto found = std::find_if(impl_->added_tokens.begin(), impl_->added_tokens.end(),
      [&](const AddedToken& token) { return token.content == content; });
  if (found == impl_->added_tokens.end()) impl_->added_tokens.push_back({id, std::string(content), true});
  else found->special = true;
  std::stable_sort(impl_->added_tokens.begin(), impl_->added_tokens.end(),
      [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });
  impl_->special_token_overrides[std::string(role)] = content;
  impl_->backend_json = updated_json;
  return id;
}

bool Tokenizer::is_added_token(std::uint32_t id) const {
  return id < impl_->is_added.size() && impl_->is_added[id];
}

std::string Tokenizer::decode(
    const std::vector<std::uint32_t>& token_ids,
    bool skip_special_tokens) const {
  return decode(std::span<const std::uint32_t>(token_ids),
                skip_special_tokens);
}

std::string Tokenizer::decode(
    std::span<const std::uint32_t> token_ids,
    bool skip_special_tokens) const {
  std::string result;
  for (const std::uint32_t id : token_ids) {
    // tokenizers' decode drops IDs without a vocabulary entry (the rows a
    // checkpoint pads its vocab_size with, which sampling can pick).
    if (id >= impl_->token_by_id.size() || impl_->token_by_id[id].empty()) {
      continue;
    }
    if (skip_special_tokens && impl_->is_special[id]) {
      continue;
    }
    const std::string& token = impl_->token_by_id[id];
    if (impl_->is_added[id]) {
      result += token;
      continue;
    }
    for (const Codepoint codepoint : decode_utf8(token)) {
      const auto found = impl_->codepoint_to_byte.find(codepoint.value);
      if (found == impl_->codepoint_to_byte.end()) {
        throw std::runtime_error("Vocabulary token is not byte-level encoded");
      }
      result.push_back(static_cast<char>(found->second));
    }
  }
  return result;
}

std::size_t Tokenizer::vocabulary_size() const {
  return impl_->token_by_id.size();
}

const std::vector<std::string>& Tokenizer::encoded_vocabulary() const {
  return impl_->token_by_id;
}

const std::string& Tokenizer::backend_json() const {
  return impl_->backend_json;
}

}  // namespace qvac_grid
