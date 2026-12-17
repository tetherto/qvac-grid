// DeepSeek V4 output parsing by token id through deepseek-recipe 0.2.0 (see
// include/qvac_grid/models/deepseek_v4/deepseek_recipe.h).
//
// StreamDecoder, OutputParser, PendingOutput and the chat chunk generator
// port deepseek-recipe 0.2.0 (stream/decoder.rs, output_parser.rs,
// processor.rs, protocol/openai/chat_completion/response/chunk_generator.rs),
// Copyright (c) 2026 DeepSeek, MIT License
// (kernels/licenses/deepseek-recipe.txt).

#include "qvac_grid/models/deepseek_v4/deepseek_recipe.h"

#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <deque>

namespace qvac_grid::deepseek_recipe {

void OutputDelta::merge(OutputDelta other) {
  reasoning += other.reasoning;
  content += other.content;
  for (auto &call : other.tool_calls) tool_calls.push_back(std::move(call));
}

std::string utf8_lossy(std::string_view bytes) {
  static constexpr std::string_view kReplacement = "\xEF\xBF\xBD";
  std::string out;
  out.reserve(bytes.size());
  std::size_t i = 0;
  const auto byte = [&](std::size_t at) { return static_cast<unsigned char>(bytes[at]); };
  while (i < bytes.size()) {
    const unsigned char lead = byte(i);
    if (lead < 0x80) {
      out.push_back(static_cast<char>(lead));
      ++i;
      continue;
    }
    std::size_t length = 0;
    unsigned char low = 0x80, high = 0xbf;
    if (lead >= 0xc2 && lead <= 0xdf) {
      length = 2;
    } else if (lead >= 0xe0 && lead <= 0xef) {
      length = 3;
      if (lead == 0xe0) low = 0xa0;
      if (lead == 0xed) high = 0x9f;
    } else if (lead >= 0xf0 && lead <= 0xf4) {
      length = 4;
      if (lead == 0xf0) low = 0x90;
      if (lead == 0xf4) high = 0x8f;
    } else {
      out += kReplacement;
      ++i;
      continue;
    }
    // Substitution of maximal subparts: consume the valid prefix of the
    // sequence; an incomplete one becomes a single replacement character.
    std::size_t consumed = 1;
    bool valid = true;
    for (std::size_t k = 1; k < length; ++k) {
      if (i + k >= bytes.size()) {
        valid = false;
        break;
      }
      const unsigned char c = byte(i + k);
      const unsigned char lo = k == 1 ? low : 0x80;
      const unsigned char hi = k == 1 ? high : 0xbf;
      if (c < lo || c > hi) {
        valid = false;
        break;
      }
      ++consumed;
    }
    if (valid) {
      out.append(bytes.substr(i, length));
      i += length;
    } else {
      out += kReplacement;
      i += consumed;
    }
  }
  return out;
}

namespace {

constexpr std::string_view kReplacementCharacter = "\xEF\xBF\xBD";
constexpr std::string_view kDsml = "｜DSML｜";
constexpr std::string_view kThinkingEnd = "</think>";

// --- decoder.rs StreamDecoder ------------------------------------------------

struct DecodedText {
  std::string content;
  std::size_t token_count = 0;
  bool is_special_token = false;
};

class StreamDecoder {
public:
  explicit StreamDecoder(const Tokenizer &tokenizer) : tokenizer_(tokenizer) {}

  std::vector<DecodedText> decode_incrementally(std::span<const std::uint32_t> token_ids) {
    std::vector<DecodedText> pieces;
    for (const std::uint32_t id : token_ids) {
      if (tokenizer_.is_added_token(id)) {
        flush(true, false, pieces);
        ids_.push_back(id);
        flush(true, true, pieces);
      } else {
        ids_.push_back(id);
      }
    }
    flush(false, false, pieces);
    return pieces;
  }

private:
  void flush(bool force, bool is_special_token, std::vector<DecodedText> &pieces) {
    if (ids_.empty()) return;
    std::string content = utf8_lossy(tokenizer_.decode(ids_, false));
    if (content.empty() || (!force && content.ends_with(kReplacementCharacter))) return;
    pieces.push_back({std::move(content), ids_.size(), is_special_token});
    ids_.clear();
  }

  const Tokenizer &tokenizer_;
  std::vector<std::uint32_t> ids_;
};

// --- output_parser.rs --------------------------------------------------------

enum class ChunkKind { Text, PlainTokens, SpecialToken };

enum class Action {
  Content,
  ToSpace,
  Skip,
  SkipInvalid,
  StopSequence,
  ToolCallBegin,
  ToolName,
  ToolNameEnd,
  LabelToolCallArguments,
  ToolCallArgumentsText,
  ToolCallArgumentsEnd,
  Reasoning,
  Label,
};

// OutputAction with its payload (the label text, closing text or whether
// argument text is a string value).
struct OutputAction {
  Action action = Action::Skip;
  std::string_view text;
  bool is_string_value = false;
  bool operator==(const OutputAction &other) const {
    return action == other.action && text == other.text &&
           is_string_value == other.is_string_value;
  }
};

struct ActionSegment {
  OutputAction action;
  std::size_t byte_len = 0;
};

enum class StageKind {
  Content,
  Json,
  AfterJson,
  ToolCalls,
  ToolName,
  ToolCallArguments,
  ToolCallArgumentName,
  ToolCallArgumentStringAttribute,
  ToolCallArgumentValue,
  Reasoning,
  Finished,
};
struct Stage {
  StageKind kind = StageKind::Content;
  bool flag = false;  // strips_leading_newlines / is_first_argument / is_string_value
};

using Pattern = std::vector<std::pair<unsigned char, bool>>;

Pattern make_pattern(std::initializer_list<std::pair<std::string_view, bool>> segments) {
  Pattern pattern;
  for (const auto &[text, special] : segments)
    for (const char c : text) pattern.emplace_back(static_cast<unsigned char>(c), special);
  return pattern;
}
Pattern plain_pattern(std::string_view text) { return make_pattern({{text, false}}); }

bool unit_matches(const std::pair<unsigned char, bool> &unit, unsigned char byte, ChunkKind kind) {
  if (unit.first != byte) return false;
  switch (kind) {
  case ChunkKind::Text: return true;
  case ChunkKind::PlainTokens: return !unit.second;
  case ChunkKind::SpecialToken: return unit.second;
  }
  return false;
}

std::vector<std::size_t> kmp_table(const Pattern &pattern) {
  std::vector<std::size_t> table(pattern.size(), 0);
  std::size_t len = 0;
  std::size_t i = 1;
  while (i < pattern.size()) {
    if (pattern[i] == pattern[len]) {
      ++len;
      table[i] = len;
      ++i;
    } else if (len != 0) {
      len = table[len - 1];
    } else {
      table[i] = 0;
      ++i;
    }
  }
  return table;
}

std::size_t kmp_next(const Pattern &pattern, const std::vector<std::size_t> &table,
                     std::size_t matched_len, unsigned char byte, ChunkKind kind) {
  const auto matches = [&](std::size_t len) {
    return len < pattern.size() && unit_matches(pattern[len], byte, kind);
  };
  while (matched_len > 0 && !matches(matched_len)) matched_len = table[matched_len - 1];
  if (matches(matched_len)) ++matched_len;
  return matched_len;
}

class MatchState {
public:
  enum class Kind { Marker, NewlinesAndMarker, LeadingNewline };
  static MatchState marker(Pattern pattern) {
    MatchState state(Kind::Marker);
    state.table_ = kmp_table(pattern);
    state.pattern_ = std::move(pattern);
    return state;
  }
  static MatchState newlines_and_marker(Pattern pattern) {
    MatchState state(Kind::NewlinesAndMarker);
    state.table_ = kmp_table(pattern);
    state.pattern_ = std::move(pattern);
    return state;
  }
  static MatchState leading_newline() { return MatchState(Kind::LeadingNewline); }

  bool feed(unsigned char byte, ChunkKind kind) {
    switch (kind_) {
    case Kind::Marker:
      matched_len_ = kmp_next(pattern_, table_, matched_len_, byte, kind);
      return matched_len_ == pattern_.size();
    case Kind::NewlinesAndMarker:
      if (matched_len_ == 0 && byte == '\n') {
        ++newline_count_;
      } else {
        const std::size_t next = kmp_next(pattern_, table_, matched_len_, byte, kind);
        if (next <= matched_len_) newline_count_ = 0;
        matched_len_ = next;
      }
      return matched_len_ == pattern_.size();
    case Kind::LeadingNewline:
      if (is_first_byte_) matched_ = byte == '\n';
      is_first_byte_ = false;
      return matched_;
    }
    return false;
  }
  [[nodiscard]] std::size_t matching_len() const {
    switch (kind_) {
    case Kind::Marker: return matched_len_;
    case Kind::NewlinesAndMarker: return matched_len_ + newline_count_;
    case Kind::LeadingNewline: return matched_ ? 1 : 0;
    }
    return 0;
  }

private:
  explicit MatchState(Kind kind) : kind_(kind) {}
  Kind kind_;
  Pattern pattern_;
  std::vector<std::size_t> table_;
  std::size_t matched_len_ = 0;
  std::size_t newline_count_ = 0;
  bool is_first_byte_ = true;
  bool matched_ = false;
};

struct MatchBranch {
  MatchState state;
  Stage next_stage;
  OutputAction action_on_matched;
};

struct ParserState {
  ParserState(Stage stage, const ParsingOptions &options) {
    const Pattern dsml_open = make_pattern({{"<", false}, {kDsml, true}});
    const Pattern dsml_close = make_pattern({{"</", false}, {kDsml, true}});
    const Pattern thinking_end = make_pattern({{kThinkingEnd, true}});
    const auto add = [&](MatchState state, Stage next, OutputAction action) {
      branches.push_back({std::move(state), next, action});
    };
    const auto add_tool_calls_open = [&] {
      add(MatchState::newlines_and_marker(dsml_open), {StageKind::ToolCalls},
          {Action::Skip});
    };
    switch (stage.kind) {
    case StageKind::Content:
      if (options.parse_json_output) {
        for (const std::string_view marker : {"```json\n", "```\n"})
          add(MatchState::marker(plain_pattern(marker)), {StageKind::Json}, {Action::Skip});
        for (const std::string_view marker : {"{", "["})
          add(MatchState::marker(plain_pattern(marker)), {StageKind::Json},
              {Action::Label, marker});
      }
      // No stop sequences are passed to recipe.
      if (options.parse_tool_calls) add_tool_calls_open();
      if (stage.flag)
        add(MatchState::leading_newline(), {StageKind::Content, true}, {Action::Skip});
      add(MatchState::marker(thinking_end), {StageKind::Content, false},
          {Action::SkipInvalid, "extra_end_of_thinking"});
      action_on_unmatched = {options.parse_json_output ? Action::ToSpace : Action::Content};
      break;
    case StageKind::Json:
      add(MatchState::marker(plain_pattern("\n```")), {StageKind::AfterJson}, {Action::Skip});
      action_on_unmatched = {Action::Content};
      break;
    case StageKind::AfterJson:
      if (options.parse_tool_calls) add_tool_calls_open();
      action_on_unmatched = {Action::ToSpace};
      break;
    case StageKind::ToolCalls:
      add(MatchState::marker(plain_pattern("invoke name=\"")), {StageKind::ToolName},
          {Action::ToolCallBegin});
      add(MatchState::marker(make_pattern({{"</", false}, {kDsml, true}, {"tool_calls>", false}})),
          {StageKind::Finished}, {Action::Skip});
      add(MatchState::marker(make_pattern({{"</", false}, {kDsml, true}, {" calls>", false}})),
          {StageKind::Finished}, {Action::Skip});
      action_on_unmatched = {Action::Skip};
      break;
    case StageKind::ToolName:
      add(MatchState::marker(plain_pattern("\"")), {StageKind::ToolCallArguments, true},
          {Action::ToolNameEnd});
      action_on_unmatched = {Action::ToolName};
      break;
    case StageKind::ToolCallArguments:
      add(MatchState::marker(plain_pattern("parameter name=")), {StageKind::ToolCallArgumentName},
          {Action::LabelToolCallArguments, stage.flag ? "{" : ", "});
      add(MatchState::marker(dsml_close), {StageKind::ToolCalls},
          {Action::ToolCallArgumentsEnd, stage.flag ? "{}" : "}"});
      action_on_unmatched = {Action::Skip};
      break;
    case StageKind::ToolCallArgumentName:
      add(MatchState::marker(plain_pattern(" ")), {StageKind::ToolCallArgumentStringAttribute},
          {Action::LabelToolCallArguments, ": "});
      action_on_unmatched = {Action::ToolCallArgumentsText, {}, false};
      break;
    case StageKind::ToolCallArgumentStringAttribute:
      add(MatchState::marker(plain_pattern("true\">")), {StageKind::ToolCallArgumentValue, true},
          {Action::LabelToolCallArguments, "\""});
      add(MatchState::marker(plain_pattern("false\">")), {StageKind::ToolCallArgumentValue, false},
          {Action::Skip});
      action_on_unmatched = {Action::Skip};
      break;
    case StageKind::ToolCallArgumentValue:
      add(MatchState::marker(dsml_close), {StageKind::ToolCallArguments, false},
          stage.flag ? OutputAction{Action::LabelToolCallArguments, "\""} : OutputAction{Action::Skip});
      action_on_unmatched = {Action::ToolCallArgumentsText, {}, stage.flag};
      break;
    case StageKind::Reasoning:
      if (options.parse_tool_calls) add_tool_calls_open();
      if (stage.flag)
        add(MatchState::leading_newline(), {StageKind::Reasoning, true}, {Action::Skip});
      add(MatchState::newlines_and_marker(thinking_end), {StageKind::Content, true}, {Action::Skip});
      action_on_unmatched = {Action::Reasoning};
      break;
    case StageKind::Finished:
      action_on_unmatched = {Action::SkipInvalid, "content_after_finished"};
      break;
    }
  }

  std::vector<MatchBranch> branches;
  OutputAction action_on_unmatched;
  std::size_t buffered_len = 0;
};

class OutputParser {
public:
  explicit OutputParser(ParsingOptions options) : options_(options) {
    Stage stage{StageKind::Content, true};
    if (options_.thinking_initial_stage) {
      switch (*options_.thinking_initial_stage) {
      case ThinkingInitialStage::ReasoningStart: stage = {StageKind::Reasoning, true}; break;
      case ThinkingInitialStage::ReasoningContinuation: stage = {StageKind::Reasoning, false}; break;
      case ThinkingInitialStage::ContentContinuation: stage = {StageKind::Content, false}; break;
      }
    }
    state_ = std::make_unique<ParserState>(stage, options_);
  }

  // State::feed: a matched branch emits the unmatched bytes before it and the
  // match itself, then the parser continues in the branch's next stage.
  std::vector<ActionSegment> feed(std::string_view content, ChunkKind kind) {
    std::vector<ActionSegment> actions;
    for (const char c : content) {
      const unsigned char byte = static_cast<unsigned char>(c);
      ParserState &state = *state_;
      ++state.buffered_len;
      const MatchBranch *matched = nullptr;
      for (MatchBranch &branch : state.branches) {
        if (branch.state.feed(byte, kind)) {
          matched = &branch;
          break;
        }
      }
      if (matched != nullptr) {
        const std::size_t matching_len = matched->state.matching_len();
        if (matching_len < state.buffered_len)
          actions.push_back({state.action_on_unmatched, state.buffered_len - matching_len});
        if (matching_len > 0) actions.push_back({matched->action_on_matched, matching_len});
        const Stage next = matched->next_stage;
        state_ = std::make_unique<ParserState>(next, options_);
      }
    }
    ParserState &state = *state_;
    std::size_t matching_len = 0;
    for (const MatchBranch &branch : state.branches)
      matching_len = std::max(matching_len, branch.state.matching_len());
    if (matching_len < state.buffered_len) {
      actions.push_back({state.action_on_unmatched, state.buffered_len - matching_len});
      state.buffered_len = matching_len;
    }
    return actions;
  }

  [[nodiscard]] std::vector<ActionSegment> finish() const {
    if (state_->buffered_len == 0) return {};
    return {{state_->action_on_unmatched, state_->buffered_len}};
  }

private:
  ParsingOptions options_;
  std::unique_ptr<ParserState> state_;
};

// serde_json::to_string of a string, without its quotes.
std::string escape_json_string(const std::string &content) {
  const std::string quoted = json::quote_string(content);
  return quoted.substr(1, quoted.size() - 2);
}

// The chunk generator's output for one parsed chunk: reasoning, content and
// tool-call pieces, and whether the chunk carries a finish_reason.
struct GeneratedChunk {
  OutputDelta delta;
  bool finish = false;
};

}  // namespace

// Incremental decoding and output parsing of one choice (push a token chunk,
// push a finish, or close), with the chat completion chunk generator's
// tool-call indexing.
class DeepSeekRecipeOutputParser::Processor {
public:
  Processor(const Tokenizer &tokenizer, ParsingOptions options)
      : decoder_(tokenizer), parser_(options) {}

  [[nodiscard]] bool finished() const noexcept { return finished_; }

  std::vector<GeneratedChunk> push_tokens(std::span<const std::uint32_t> ids) {
    std::vector<GeneratedChunk> out;
    if (finished_) return out;
    for (DecodedText &piece : decoder_.decode_incrementally(ids)) {
      const ChunkKind kind = piece.is_special_token ? ChunkKind::SpecialToken : ChunkKind::PlainTokens;
      std::vector<ActionSegment> actions = parser_.feed(piece.content, kind);
      chunks_.push_back(std::move(piece.content));
      apply_actions(std::move(actions), out);
    }
    return out;
  }

  // A finish, or the end of input (close): the parser's final flush and the
  // finish chunk.
  std::vector<GeneratedChunk> finish() {
    std::vector<GeneratedChunk> out;
    if (finished_) return out;
    apply_actions(parser_.finish(), out);
    GeneratedChunk finish_chunk;
    finish_chunk.finish = true;
    out.push_back(std::move(finish_chunk));
    finished_ = true;
    return out;
  }

private:
  void take_piece(ActionSegment segment, std::vector<GeneratedChunk> &out) {
    if (chunks_.empty()) return;
    std::string piece = std::move(chunks_.front());
    chunks_.pop_front();
    if (segment.byte_len < piece.size()) {
      chunks_.push_front(piece.substr(segment.byte_len));
      piece.resize(segment.byte_len);
    }
    const bool is_first_piece = !(previous_piece_action_ == segment.action);
    previous_piece_action_ = segment.action;
    GeneratedChunk chunk;
    switch (segment.action.action) {
    case Action::Content:
      chunk.delta.content = std::move(piece);
      break;
    case Action::Reasoning:
      chunk.delta.reasoning = std::move(piece);
      break;
    case Action::ToSpace:
      chunk.delta.content = " ";
      break;
    case Action::Skip:
    case Action::SkipInvalid:
    case Action::StopSequence:
    case Action::ToolCallBegin:
      return;
    case Action::ToolName:
      tool_name_buffer_ += piece;
      return;
    case Action::ToolNameEnd:
      if (!is_first_piece) return;
      chunk.delta.tool_calls.push_back(
          {next_tool_call_index_++, std::string(), std::move(tool_name_buffer_)});
      tool_name_buffer_.clear();
      break;
    case Action::LabelToolCallArguments:
    case Action::ToolCallArgumentsEnd:
      if (!is_first_piece) return;
      if (!arguments_delta(std::string(segment.action.text), chunk)) return;
      break;
    case Action::ToolCallArgumentsText:
      if (!arguments_delta(segment.action.is_string_value ? escape_json_string(piece) : piece, chunk))
        return;
      break;
    case Action::Label:
      if (!is_first_piece) return;
      chunk.delta.content = std::string(segment.action.text);
      break;
    }
    out.push_back(std::move(chunk));
  }

  // Arguments without a preceding named call have no index and are dropped.
  bool arguments_delta(std::string arguments, GeneratedChunk &chunk) {
    if (next_tool_call_index_ == 0) return false;
    chunk.delta.tool_calls.push_back({next_tool_call_index_ - 1, std::move(arguments), std::nullopt});
    return true;
  }

  void apply_whole_chunks(ActionSegment &segment, std::vector<GeneratedChunk> &out) {
    while (!chunks_.empty() && chunks_.front().size() <= segment.byte_len) {
      const std::size_t front_len = chunks_.front().size();
      take_piece({segment.action, front_len}, out);
      segment.byte_len -= front_len;
    }
  }

  void apply_actions(std::vector<ActionSegment> actions, std::vector<GeneratedChunk> &out) {
    std::optional<ActionSegment> pending = std::move(pending_segment_);
    pending_segment_.reset();
    for (const ActionSegment &segment : actions) {
      if (pending) {
        if (segment.action == pending->action) {
          pending->byte_len += segment.byte_len;
        } else {
          apply_whole_chunks(*pending, out);
          if (pending->byte_len > 0) take_piece(*pending, out);
          *pending = segment;
        }
      } else {
        pending = segment;
      }
    }
    if (pending) apply_whole_chunks(*pending, out);
    pending_segment_ = pending;
  }

  StreamDecoder decoder_;
  OutputParser parser_;
  std::deque<std::string> chunks_;
  std::optional<ActionSegment> pending_segment_;
  std::string tool_name_buffer_;
  OutputAction previous_piece_action_{Action::Skip};
  std::size_t next_tool_call_index_ = 0;
  bool finished_ = false;
};

// --- DeepSeekRecipeOutputParser -----------------------------------------------

namespace {

// Python len() of a str: code points.
std::size_t code_points(std::string_view text) {
  std::size_t count = 0;
  for (const char c : text)
    if ((static_cast<unsigned char>(c) & 0xc0) != 0x80) ++count;
  return count;
}

// The byte offset of code point `index`.
std::size_t byte_offset(std::string_view text, std::size_t index) {
  std::size_t count = 0;
  for (std::size_t at = 0; at < text.size(); ++at) {
    if ((static_cast<unsigned char>(text[at]) & 0xc0) == 0x80) continue;
    if (count == index) return at;
    ++count;
  }
  return text.size();
}

constexpr std::size_t kMaxUtf8Bytes = 4;

}  // namespace

DeepSeekRecipeOutputParser::DeepSeekRecipeOutputParser(const Tokenizer &tokenizer,
                                                       const Options &options)
    : tokenizer_(tokenizer),
      processor_(std::make_unique<Processor>(
          tokenizer, ParsingOptions{options.parse_tool_calls, options.parse_json_output,
                                    options.thinking_stage})),
      reasoning_as_content_(!options.separate_reasoning),
      hold_reasoning_(options.separate_reasoning && !options.stream_reasoning) {
  std::size_t longest = 1;
  for (const std::string &stop : options.stop) longest = std::max(longest, code_points(stop));
  if (!options.stop.empty()) {
    longest = 0;
    for (const std::string &stop : options.stop) longest = std::max(longest, code_points(stop));
  }
  stop_hold_chars_ = longest == 0 ? 0 : longest - 1;
}

DeepSeekRecipeOutputParser::~DeepSeekRecipeOutputParser() = default;

std::vector<std::uint32_t> DeepSeekRecipeOutputParser::release_pending_ids() {
  std::size_t held = pending_ids_.size();
  while (held > 0) {
    const std::span<const std::uint32_t> suffix(pending_ids_.data() + held,
                                                pending_ids_.size() - held);
    if (!(stop_hold_chars_ > code_points(utf8_lossy(tokenizer_.decode(suffix, false))))) break;
    --held;
  }
  std::vector<std::uint32_t> ready(pending_ids_.begin(),
                                   pending_ids_.begin() + static_cast<std::ptrdiff_t>(held));
  pending_ids_.erase(pending_ids_.begin(), pending_ids_.begin() + static_cast<std::ptrdiff_t>(held));
  return ready;
}

OutputDelta DeepSeekRecipeOutputParser::feed(std::span<const std::uint32_t> token_ids) {
  consumed_ += token_ids.size();
  if (processor_->finished()) return {};
  pending_ids_.insert(pending_ids_.end(), token_ids.begin(), token_ids.end());
  const std::vector<std::uint32_t> ready = release_pending_ids();
  if (ready.empty()) return {};
  const auto chunks = processor_->push_tokens(ready);
  std::vector<OutputDelta> deltas;
  std::vector<bool> finishes;
  for (const auto &chunk : chunks) {
    deltas.push_back(chunk.delta);
    finishes.push_back(chunk.finish);
  }
  return this->deltas(deltas, finishes);
}

std::vector<std::uint32_t>
DeepSeekRecipeOutputParser::cut_at_stop_string(std::vector<std::uint32_t> ids,
                                               const std::string &stop, bool keep_stop) const {
  // The scheduler matched `stop` in the decoded text and ended on the token
  // completing it; the earliest match ending there starts at most
  // len(stop) - 1 characters before that token.
  const auto decode = [&](std::size_t from) {
    return utf8_lossy(tokenizer_.decode(
        std::span<const std::uint32_t>(ids.data() + from, ids.size() - from), false));
  };
  if (ids.empty()) return ids;
  std::size_t start = ids.size() - 1;
  std::string text = decode(start);
  const std::size_t reach = code_points(text) + code_points(stop) - 1;
  std::size_t tokens_past_reach = 0;
  while (start > 0 && (text.find(stop) == std::string::npos || code_points(text) < reach)) {
    if (code_points(text) >= reach) {
      if (tokens_past_reach == kMaxUtf8Bytes) break;
      ++tokens_past_reach;
    }
    --start;
    text = decode(start);
  }
  std::size_t cut = text.find(stop);
  if (cut == std::string::npos) return ids;
  if (keep_stop) cut += stop.size();
  std::vector<std::uint32_t> result(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(start));
  const auto encoded = tokenizer_.encode(std::string_view(text).substr(0, cut));
  result.insert(result.end(), encoded.begin(), encoded.end());
  return result;
}

OutputDelta DeepSeekRecipeOutputParser::finish(std::span<const std::uint32_t> token_ids,
                                               const FinishReason &finish_reason,
                                               bool keep_matched_stop) {
  consumed_ += token_ids.size();
  if (processor_->finished()) return {};
  std::vector<std::uint32_t> ids = std::move(pending_ids_);
  pending_ids_.clear();
  ids.insert(ids.end(), token_ids.begin(), token_ids.end());
  if (finish_reason.matched_string) {
    ids = cut_at_stop_string(std::move(ids), *finish_reason.matched_string, keep_matched_stop);
  } else if (finish_reason.matched_token && !keep_matched_stop && !ids.empty() &&
             ids.back() == *finish_reason.matched_token) {
    ids.pop_back();
  }
  std::vector<GeneratedChunk> chunks;
  if (!ids.empty()) chunks = processor_->push_tokens(ids);
  // Stop and length push the backend finish; an abort flushes the parse
  // without one. Both end the stream the same way for the chunks read here.
  for (auto &chunk : processor_->finish()) chunks.push_back(std::move(chunk));
  std::vector<OutputDelta> deltas;
  std::vector<bool> finishes;
  for (const auto &chunk : chunks) {
    deltas.push_back(chunk.delta);
    finishes.push_back(chunk.finish);
  }
  return this->deltas(deltas, finishes);
}

OutputDelta DeepSeekRecipeOutputParser::deltas(const std::vector<OutputDelta> &chunks,
                                               const std::vector<bool> &finish_chunks) {
  OutputDelta delta;
  for (std::size_t index = 0; index < chunks.size(); ++index) {
    std::string reasoning = chunks[index].reasoning;
    std::string content = chunks[index].content;
    std::vector<ToolCallDelta> tool_calls = chunks[index].tool_calls;
    if (reasoning_as_content_) {
      content = reasoning + content;
      reasoning.clear();
    }
    if (hold_reasoning_) {
      held_reasoning_ += reasoning;
      reasoning.clear();
      if (!content.empty() || !tool_calls.empty() || finish_chunks[index]) {
        reasoning = std::move(held_reasoning_);
        held_reasoning_.clear();
      }
    }
    delta.merge({std::move(reasoning), std::move(content), std::move(tool_calls)});
  }
  return delta;
}

}  // namespace qvac_grid::deepseek_recipe
