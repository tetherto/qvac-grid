#include "qvac_grid/speculative/eagle_utils.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/Parallel.h>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    at::set_num_threads(1);
    const std::filesystem::path dir(argv[1]);
    TorchCheckpoint tensors(dir);
    std::ifstream file(dir / "cases.json");
    std::stringstream text; text << file.rdbuf();
    const auto cases = json::parse(text.str());
    std::size_t checks = 0;
    for (const auto& c : cases.array()) {
      const auto id = c.at("id").string();
      const auto bs = c.at("bs").integer(), topk = c.at("topk").integer();
      const auto steps = c.at("steps").integer(), width = c.at("width").integer();
      const auto load = [&](const std::string& key) { return tensors.load(id+"."+key); };
      const auto compare = [&](const at::Tensor& actual, const std::string& key) {
        const auto expected = load(key);
        if (actual.scalar_type() != expected.scalar_type() || !at::equal(actual, expected))
          throw std::runtime_error("case " + id + " mismatch " + key);
        ++checks;
      };
      at::Tensor hidden = c.at("hidden").string() == "none" ? at::Tensor{} : load("hidden");
      at::Tensor scores;
      std::vector<at::Tensor> score_list, token_list, parent_list;
      for (std::int64_t step = 0; step < steps; ++step) {
        const auto suffix = "." + std::to_string(step);
        const auto out = select_top_k_tokens(step, load("p"+suffix), load("tokens"+suffix), hidden, scores, topk);
        compare(out.input_ids, "ids"+suffix);
        if (hidden.defined()) compare(out.hidden_states, "hidden_out"+suffix);
        else if (out.hidden_states.defined()) throw std::runtime_error("optional hidden changed");
        compare(out.scores, "scores"+suffix);
        compare(out.tree_info.scores, "tree_scores"+suffix);
        compare(out.tree_info.tokens, "tree_tokens"+suffix);
        compare(out.tree_info.parents, "parents"+suffix);
        hidden = out.hidden_states; scores = out.scores;
        score_list.push_back(out.tree_info.scores); token_list.push_back(out.tree_info.tokens);
        parent_list.push_back(out.tree_info.parents);
      }
      const auto draft = organize_draft_results(score_list, token_list, parent_list, width);
      compare(draft.parent_list, "parent_list"); compare(draft.top_scores_index, "selected");
      compare(draft.draft_tokens, "draft");
      const auto lens = load("lens");
      for (int mode = 0; mode < 3; ++mode) for (int reuse = 0; reuse < 2; ++reuse)
        for (int fill = 0; fill < 2; ++fill) {
          if (mode == 0 && !reuse && !fill) continue;
          const auto prefix = "tree."+std::to_string(mode)+"."+std::to_string(reuse)+"."+std::to_string(fill)+".";
          const auto dtype = mode != 2 ? at::kBool : width <= 8 ? at::kByte : width <= 16 ? at::kUInt16 : at::kUInt32;
          auto buf = reuse ? at::zeros(load(prefix+"mask").sizes(), at::TensorOptions().dtype(dtype)) : at::Tensor{};
          const EagleTreeKernel kernel = [&](const at::Tensor& parents, const at::Tensor& selected,
              const at::Tensor& lengths, EagleTree& out, std::int64_t k, std::int64_t s,
              std::int64_t w, TreeMaskMode m) {
            compare(parents, "parent_list"); compare(selected, "selected"); compare(lengths, "lens");
            if (k != topk || s != steps || w != width || static_cast<int>(m) != mode)
              throw std::runtime_error("tree kernel scalar contract changed");
            out.positions.copy_(at::arange(out.positions.numel(), out.positions.options()));
          };
          const auto out = build_tree_kernel_efficient(kernel, load("bonus"), draft.parent_list,
              draft.top_scores_index, draft.draft_tokens, lens, lens.sum().item<std::int64_t>(),
              topk, steps, width, static_cast<TreeMaskMode>(mode), buf, fill);
          if (reuse && out.tree_mask.data_ptr() != buf.data_ptr()) throw std::runtime_error("mask buffer replaced");
          if (out.tree_mask.scalar_type() != dtype) throw std::runtime_error("mask dtype changed");
          compare(mode == 2 && width > 8 ? out.tree_mask.to(at::kLong) : out.tree_mask, prefix+"mask");
          compare(out.positions, prefix+"positions");
          compare(out.retrieve_index, prefix+"index"); compare(out.retrieve_next_token, prefix+"child");
          compare(out.retrieve_next_sibling, prefix+"sibling"); compare(out.draft_tokens, prefix+"candidates");
        }
    }
    std::cout << cases.array().size() << " cases, " << checks << " exact comparisons\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
