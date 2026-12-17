#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <uniname.h>

namespace qvac_grid::stop_regex_detail {
// The stop-regex cost walk. Parse only after the Python-compatible syntax check
// in StopRegex. Noncapturing groups flatten and literal branch prefixes factor
// as in sre_parse, before the repeated-branch check.
struct CostNode {
  enum Kind { Simple, Sequence, Branch, Group, Repeat, Unsupported } kind = Simple;
  std::vector<CostNode> children;
  std::string identity;
  std::vector<std::string> members;
  std::int64_t minimum = 1, maximum = 1;
  bool character = false;
  bool operator==(const CostNode&) const = default;
};

class CostParser {
 public:
  explicit CostParser(std::string_view pattern) : pattern_(pattern) {}
  void validate() { (void)check(branch(), 1, 0, false); }
 private:
  static constexpr std::int64_t unlimited = std::int64_t{1} << 40;
  std::string_view pattern_;
  std::size_t pos_ = 0;
  bool verbose_ = false;
  static CostNode sequence(std::vector<CostNode> nodes) {
    CostNode result;
    result.kind = CostNode::Sequence; result.children = std::move(nodes);
    return result;
  }
  static void append(std::vector<CostNode>& nodes, CostNode node) {
    if (node.kind == CostNode::Sequence)
      for (auto& child : node.children) nodes.push_back(std::move(child));
    else nodes.push_back(std::move(node));
  }
  static CostNode character_class(const std::vector<CostNode>& nodes) {
    CostNode result; result.character = true;
    for (const auto& node : nodes) {
      const auto members = node.members.empty() ? std::vector<std::string>{node.identity} : node.members;
      for (const auto& member : members)
        if (std::find(result.members.begin(),result.members.end(),member) == result.members.end())
          result.members.push_back(member);
    }
    if (result.members.size() == 1 && result.members.front().starts_with("literal:")) {
      result.identity = result.members.front(); result.members.clear();
    } else {
      result.identity = "class:";
      for (const auto& member : result.members) result.identity += member + ";";
    }
    return result;
  }
  void space() {
    while (verbose_ && pos_ < pattern_.size()) {
      if (std::string_view(" \t\n\r\f\v").find(pattern_[pos_]) != std::string_view::npos) ++pos_;
      else if (pattern_[pos_] == '#') {
        while (pos_ < pattern_.size() && pattern_[pos_] != '\n') ++pos_;
      } else break;
    }
  }
  CostNode branch() {
    std::vector<CostNode> alternatives;
    do {
      if (!alternatives.empty()) ++pos_;  // |
      std::vector<CostNode> nodes;
      for (;;) {
        space();
        if (pos_ == pattern_.size() || pattern_[pos_] == '|' || pattern_[pos_] == ')') break;
        auto node = atom();
        space();
        std::int64_t low = 1, high = 1;
        bool repeat = false;
        if (pos_ < pattern_.size()) {
          const auto c = pattern_[pos_];
          if (c == '*' || c == '+' || c == '?') {
            ++pos_; repeat = true;
            low = c == '+' ? 1 : 0; high = c == '?' ? 1 : unlimited;
          } else if (c == '{') {
            const auto begin = pos_++;
            const auto number = [&]() {
              auto start = pos_;
              while (pos_ < pattern_.size() && pattern_[pos_] >= '0' && pattern_[pos_] <= '9') ++pos_;
              std::int64_t value = 0;
              if (start != pos_ && std::from_chars(pattern_.data()+start,
                  pattern_.data()+pos_, value).ec != std::errc{}) value = unlimited;
              return value;
            };
            const auto start = pos_; low = number(); high = low;
            const bool comma = pos_ < pattern_.size() && pattern_[pos_] == ',';
            if (comma) { ++pos_; auto at = pos_; high = number(); if (at == pos_) high = unlimited; }
            if (pos_ < pattern_.size() && pattern_[pos_] == '}' && (pos_ > start || comma)) {
              ++pos_; repeat = true;
            } else pos_ = begin;
          }
        }
        if (repeat) {
          if (pos_ < pattern_.size() && (pattern_[pos_] == '?' || pattern_[pos_] == '+')) ++pos_;
          CostNode repeated; repeated.kind = CostNode::Repeat;
          repeated.minimum = low; repeated.maximum = high;
          repeated.children.push_back(std::move(node)); node = std::move(repeated);
        }
        append(nodes, std::move(node));
      }
      alternatives.push_back(sequence(std::move(nodes)));
    } while (pos_ < pattern_.size() && pattern_[pos_] == '|');
    if (alternatives.size() == 1) return std::move(alternatives.front());
    std::vector<CostNode> prefix;
    for (;;) {
      if (alternatives.front().children.empty()) break;
      const auto first = alternatives.front().children.front();
      if (!std::all_of(alternatives.begin(), alternatives.end(), [&](const auto& arm) {
          return !arm.children.empty() && arm.children.front() == first; })) break;
      prefix.push_back(first);
      for (auto& arm : alternatives) arm.children.erase(arm.children.begin());
    }
    const bool character_set = std::all_of(alternatives.begin(), alternatives.end(), [](const auto& arm) {
      return arm.children.size() == 1 && arm.children.front().character;
    });
    CostNode choice;
    if (character_set) {
      std::vector<CostNode> characters;
      for (const auto& arm : alternatives) characters.push_back(arm.children.front());
      choice = character_class(characters);
    }
    else { choice.kind = CostNode::Branch; choice.children = std::move(alternatives); }
    prefix.push_back(std::move(choice));
    return sequence(std::move(prefix));
  }
  CostNode atom() {
    const auto start = pos_;
    const auto c = pattern_[pos_++];
    CostNode node;
    node.identity = std::string(1, c);
    node.character = c != '^' && c != '$' && c != '.';
    if (c == '^' || c == '$') node.minimum = node.maximum = 0;
    if (c == '\\') {
      const auto escape = pattern_[pos_++];
      if (escape >= '1' && escape <= '9') {
        auto at = pos_-1;
        while (pos_ < pattern_.size() && pos_-at < 3 && pattern_[pos_] >= '0' && pattern_[pos_] <= '9') ++pos_;
        const auto digits = pattern_.substr(at, pos_-at);
        if (digits.size() != 3 || digits.find_first_not_of("01234567") != digits.npos)
          node.kind = CostNode::Unsupported;
        else {
          std::uint32_t point = 0;
          std::from_chars(digits.data(), digits.data()+digits.size(),point,8);
          node.identity = "literal:" + std::to_string(point); return node;
        }
      } else if (escape == 'A' || escape == 'Z' || escape == 'b' || escape == 'B') {
        node.minimum = node.maximum = 0; node.character = false;
      } else if (escape == 'x' || escape == 'u' || escape == 'U') {
        const auto count = escape == 'x' ? 2 : escape == 'u' ? 4 : 8;
        std::uint32_t point = 0;
        std::from_chars(pattern_.data()+pos_, pattern_.data()+pos_+count, point, 16);
        pos_ += count; node.identity = "literal:" + std::to_string(point); return node;
      } else if (escape == 'N' && pos_ < pattern_.size() && pattern_[pos_] == '{') {
        const auto begin = ++pos_;
        while (pos_ < pattern_.size() && pattern_[pos_++] != '}') {}
        const auto name = std::string(pattern_.substr(begin,pos_-begin-1));
        node.identity = "literal:" + std::to_string(unicode_name_character(name.c_str()));
        return node;
      } else if (escape == '0') {
        for (int i = 0; i < 2 && pos_ < pattern_.size() && pattern_[pos_] >= '0' && pattern_[pos_] <= '7'; ++i) ++pos_;
        std::uint32_t point = 0;
        std::from_chars(pattern_.data()+start+1,pattern_.data()+pos_,point,8);
        node.identity = "literal:" + std::to_string(point); return node;
      } else if (std::string_view("dDsSwW").find(escape) == std::string_view::npos) {
        auto point = static_cast<unsigned char>(escape);
        const auto at = std::string_view("nrtfv a").find(escape);
        if (at != std::string_view::npos) point = std::string_view("\n\r\t\f\v \a")[at];
        node.identity = "literal:" + std::to_string(point); return node;
      }
      node.identity = std::string(pattern_.substr(start, pos_-start));
      if (node.kind == CostNode::Simple && node.character) node = character_class({node});
    } else if (c == '[') {
      if (pos_ < pattern_.size() && pattern_[pos_] == '^') ++pos_;
      if (pos_ < pattern_.size() && pattern_[pos_] == ']') ++pos_;
      while (pos_ < pattern_.size()) {
        const auto item = pattern_[pos_++];
        if (item == '\\' && pos_ < pattern_.size()) ++pos_;
        else if (item == ']') break;
      }
      node.identity = std::string(pattern_.substr(start, pos_-start));
      node.character = pattern_.substr(start, 2) != "[^";
      if (node.character) {
        CostParser member(pattern_.substr(start+1,pos_-start-2));
        std::vector<CostNode> characters;
        while (member.pos_ < member.pattern_.size()) {
          const auto at = member.pos_;
          auto item = member.class_atom();
          if (member.pattern_.substr(at,2) == "\\b") {
            item.minimum = item.maximum = 1; item.character = true; item.identity = "literal:8";
          }
          if (member.pos_+1 < member.pattern_.size() && member.pattern_[member.pos_] == '-') {
            ++member.pos_;
            auto end = member.class_atom(); item.identity = "range:" + item.identity + ":" + end.identity;
          }
          characters.push_back(std::move(item));
        }
        node = character_class(characters);
      }
    } else if (c == '(') {
      bool flatten = false;
      const auto old_verbose = verbose_;
      node.kind = CostNode::Group; node.character = false;
      if (pos_ < pattern_.size() && pattern_[pos_] == '?') {
        ++pos_;
        const auto type = pattern_[pos_++];
        if (type == '#') {
          while (pos_ < pattern_.size() && pattern_[pos_++] != ')') {}
          return sequence({});
        }
        if (type == ':') flatten = true;
        else if (type == 'P' && pos_ < pattern_.size() && pattern_[pos_] == '<') {
          while (pos_ < pattern_.size() && pattern_[pos_++] != '>') {}
        } else if (type == 'P' || type == '=' || type == '!' || type == '<' || type == '(') {
          node.kind = CostNode::Unsupported;
          // Unsupported constructs are rejected without traversing their body.
          return node;
        } else if (type != '>') {
          --pos_; bool remove = false;
          while (pos_ < pattern_.size() && pattern_[pos_] != ':' && pattern_[pos_] != ')') {
            auto flag = pattern_[pos_++];
            if (flag == '-') remove = true;
            if (flag == 'x') verbose_ = !remove;
          }
          if (pattern_[pos_++] == ')') return sequence({});
        }
      }
      auto body = branch();
      if (pos_ < pattern_.size() && pattern_[pos_] == ')') ++pos_;
      verbose_ = old_verbose;
      if (flatten) return body;
      node.children.push_back(std::move(body));
    } else if (node.character) {
      std::uint32_t point = static_cast<unsigned char>(c);
      if (point >= 0x80) {
        int count = point < 0xe0 ? 1 : point < 0xf0 ? 2 : 3;
        point &= (1u << (6-count)) - 1;
        while (count-- > 0) point = (point << 6) | (static_cast<unsigned char>(pattern_[pos_++]) & 63);
      }
      node.identity = "literal:" + std::to_string(point);
    }
    return node;
  }
  CostNode class_atom() {
    if (pattern_[pos_] == '\\') return atom();
    auto point = static_cast<std::uint32_t>(static_cast<unsigned char>(pattern_[pos_++]));
    if (point >= 0x80) {
      int count = point < 0xe0 ? 1 : point < 0xf0 ? 2 : 3;
      point &= (1u << (6-count)) - 1;
      while (count-- > 0) point = (point << 6) | (static_cast<unsigned char>(pattern_[pos_++]) & 63);
    }
    CostNode result; result.character = true; result.identity = "literal:" + std::to_string(point);
    return result;
  }
  static std::pair<std::int64_t, std::int64_t> width(const CostNode& node) {
    if (node.kind == CostNode::Simple) return {node.minimum, node.maximum};
    if (node.kind == CostNode::Repeat) {
      auto [low, high] = width(node.children.front());
      const auto multiply = [](std::int64_t a, std::int64_t b) {
        return !a || !b ? std::int64_t{0} : a >= unlimited/b ? unlimited : a*b;
      };
      return {multiply(low,node.minimum),multiply(high,node.maximum)};
    }
    std::int64_t low = node.kind == CostNode::Branch ? unlimited : 0, high = 0;
    for (const auto& child : node.children) {
      auto [a,b] = width(child);
      if (node.kind == CostNode::Branch) { low = std::min(low,a); high = std::max(high,b); }
      else { low = std::min(unlimited,low+a); high = std::min(unlimited,high+b); }
    }
    return {low,high};
  }
  static int check(const CostNode& node, std::int64_t product, int depth, bool repeated) {
    if (depth > 64) throw std::invalid_argument("stop_regex nests too deeply (limit 64)");
    int degree = 0;
    switch (node.kind) {
      case CostNode::Simple: return 0;
      case CostNode::Unsupported: throw std::invalid_argument("stop_regex uses a construct which cannot be cost-checked");
      case CostNode::Sequence:
        for (const auto& child : node.children) degree += check(child, product, depth, repeated);
        break;
      case CostNode::Group:
        degree = check(node.children.front(), product, depth+1, repeated); break;
      case CostNode::Branch:
        if (repeated) throw std::invalid_argument("stop_regex alternates inside a repetition");
        for (const auto& arm : node.children) degree = std::max(degree,check(arm,product,depth+1,repeated));
        break;
      case CostNode::Repeat: {
        const bool unbounded = node.maximum == unlimited;
        const auto factor = std::max<std::int64_t>(1,unbounded ? node.minimum : node.maximum);
        if (factor >= 512 || product*factor >= 512)
          throw std::invalid_argument("stop_regex has a repeat-count product >= 512");
        auto body_degree = check(node.children.front(),product*factor,depth+1,true);
        if (unbounded) {
          const auto [low,high] = width(node.children.front());
          if (body_degree || low != high)
            throw std::invalid_argument("stop_regex repeats a variable-length expression without a bound");
          degree = 1;
        } else degree = static_cast<int>(node.maximum)*body_degree + (node.minimum != node.maximum);
        break;
      }
    }
    if (degree > 1) throw std::invalid_argument("stop_regex has too many independent repetition choices (limit 1)");
    return degree;
  }
};
}  // namespace qvac_grid::stop_regex_detail
