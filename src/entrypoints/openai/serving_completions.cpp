#include "protocol.h"

namespace qvac_grid::http {

void convert_completion_request(const qvac_grid::json::Value::Object &root,
                                qvac_grid::NativeTokenizerManager &tokenizer,
                                std::int64_t vocab_size, GenerationRequest &result) {
    result.endpoint = EndpointKind::Completion;
    result.echo = optional_bool(root, "echo", false);
    const auto &prompt = root.at("prompt");
    if (prompt.is_string()) {
      result.prompt_text = prompt.string();
      result.prompt_token_ids = tokenizer.encode(result.prompt_text);
    } else {
      result.prompt_token_ids = parse_token_ids(prompt, "prompt");
    }
    // max_tokens defaults to 16.
    result.requested_max_new_tokens = 16;
    if (const auto *v = optional(root, "max_tokens"); v != nullptr &&
                                                      !v->is_null())
      result.requested_max_new_tokens = json_count(*v, "max_tokens");
    // Completions use OpenAI defaults (temperature/top_p 1.0);
    // generation_config.json is not consulted.
    result.sampling.defaults_source = qvac_grid::SamplingDefaultsSource::OpenAI;
    parse_sampling(root, result, vocab_size);
    // logprobs is an optional count: when set, logprobs are returned with
    // that many top alternatives.
    if (const auto *v = optional(root, "logprobs"); v != nullptr &&
                                                    !v->is_null()) {
      result.return_logprobs = true;
      result.top_logprobs = parse_top_logprobs(*v, "logprobs", vocab_size);
    }
    if (result.echo && result.return_logprobs)
      throw std::invalid_argument(
          "echo with prompt logprobs is not supported by the native runtime");
}


// Completion logprobs in OpenAI style: text offsets are not supported and
// always -1.
std::string completion_logprobs_json(
    const std::vector<qvac_grid::GenerationEvent::TokenLogprob> &entries,
    qvac_grid::NativeDetokenizerManager &detokenizer) {
  std::string tokens = "[", values = "[", top_values = "[", offsets = "[";
  for (std::size_t index = 0; index < entries.size(); ++index) {
    if (index) {
      tokens.push_back(',');
      values.push_back(',');
      top_values.push_back(',');
      offsets.push_back(',');
    }
    const auto &entry = entries[index];
    tokens += quoted_json(detokenizer.decode({entry.token_id}, false));
    values += number_json(entry.logprob);
    offsets += "-1";
    top_values.push_back('{');
    for (std::size_t top = 0; top < entry.top_logprobs.size(); ++top) {
      if (top)
        top_values.push_back(',');
      const auto &[id, logprob] = entry.top_logprobs[top];
      top_values += quoted_json(detokenizer.decode({id}, false)) + ":" +
                    number_json(logprob);
    }
    top_values.push_back('}');
  }
  return "{\"text_offset\":" + offsets + "],\"token_logprobs\":" + values +
         "],\"tokens\":" + tokens + "],\"top_logprobs\":" + top_values + "]}";
}
// One completion choice (CompletionResponseChoice).
std::string completion_choice_json(const ChoiceOutput &choice,
                                   const GenerationRequest &request,
                                   std::size_t index,
                                   qvac_grid::NativeDetokenizerManager &detokenizer) {
  const std::string prompt = request.echo
      ? (request.prompt_text.empty()
             ? detokenizer.decode(request.prompt_token_ids,
                                  request.skip_special_tokens)
             : request.prompt_text)
      : std::string();
  return "{\"index\":" + std::to_string(index) +
         ",\"text\":" +
         quoted_json(prompt + choice.result.text) +
         ",\"logprobs\":" +
         (request.return_logprobs
              ? completion_logprobs_json(choice.result.output_logprobs,
                                         detokenizer)
              : "null") +
         ",\"finish_reason\":" +
         quoted_json(finish_type_name(choice.finish.type)) +
         ",\"matched_stop\":" + matched_stop_json(choice.finish) + "}";
}
// One streamed completion chunk: every chunk carries the text delta plus
// finish_reason/matched_stop (set on the terminal chunk).
std::string completion_chunk_json(const GenerationRequest &request,
                                  std::string_view model, std::int64_t created,
                                  std::size_t index, std::string_view text,
                                  const std::string &logprobs,
                                  const FinishInfo *finish, std::string_view usage) {
  return "{\"id\":" + quoted_json(request.request_id) +
         ",\"object\":\"text_completion\",\"created\":" +
         std::to_string(created) + ",\"model\":" + quoted_json(model) +
         ",\"choices\":[{\"index\":" + std::to_string(index) +
         ",\"text\":" + quoted_json(text) +
         ",\"logprobs\":" + (logprobs.empty() ? "null" : logprobs) +
         ",\"finish_reason\":" +
         (finish ? quoted_json(finish_type_name(finish->type)) : "null") +
         ",\"matched_stop\":" + (finish ? matched_stop_json(*finish) : "null") +
         "}],\"usage\":" + (usage.empty() ? "null" : std::string(usage)) + "}";
}
std::string completion_usage_chunk_json(const GenerationRequest &request,
                                        std::string_view model,
                                        std::int64_t created,
                                        std::size_t prompt_tokens,
                                        std::size_t completion_tokens,
                                        std::size_t cached_tokens,
                                        std::size_t reasoning_tokens) {
  return "{\"id\":" + quoted_json(request.request_id) +
         ",\"object\":\"text_completion\",\"created\":" +
         std::to_string(created) + ",\"model\":" + quoted_json(model) +
         ",\"choices\":[],\"usage\":" +
         usage_json(prompt_tokens, completion_tokens, cached_tokens,
                    reasoning_tokens, true) +
         "}";
}

} // namespace qvac_grid::http
