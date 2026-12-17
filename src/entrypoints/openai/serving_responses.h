#pragma once

// /v1/responses for non-harmony models: the request is converted to a chat
// request and is then served by the chat path; the chat output is turned into
// Responses output items, non-streaming or as typed SSE events.

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "protocol.h"

namespace qvac_grid::http {

// Validates a Responses request and builds its chat request: returns the
// chat-completions body and fills `state`. Throws ResponsesHttpError (or
// std::invalid_argument) on rejection.
[[nodiscard]] std::string
convert_responses_request(std::string_view body,
                          const qvac_grid::ServingModelAdapter &serving_adapter,
                          const qvac_grid::ChatParsers &parsers,
                          std::string_view served_model,
                          std::shared_ptr<ResponsesRequestState> &state);

// After the chat request is parsed: the Responses endpoint, its request id,
// the token budget and the default temperature.
void finish_responses_request(GenerationRequest &result,
                              std::shared_ptr<const ResponsesRequestState> state,
                              std::uint32_t context_length, std::uint32_t num_reserved_tokens);

// The output items and the response object for a finished choice.
[[nodiscard]] std::string
responses_response_json(const ChoiceOutput &choice, const GenerationRequest &request,
                        std::int64_t created,
                        qvac_grid::NativeDetokenizerManager &detokenizer);

// create_error_response: the Responses error envelope.
[[nodiscard]] std::string responses_error_json(int status, std::string_view message,
                                               std::string_view type,
                                               const std::optional<std::string> &param);

// responses_stream_generator_non_harmony: typed SSE events, with the message
// items buffered until their phase (commentary before a tool call,
// final_answer otherwise) is known.
class ResponsesStream {
public:
  ResponsesStream(int client, const GenerationRequest &request, std::int64_t created);
  ~ResponsesStream();
  ResponsesStream(const ResponsesStream &) = delete;
  ResponsesStream &operator=(const ResponsesStream &) = delete;

  // response.created and response.in_progress.
  void begin();
  // One engine chunk through the request's output parser; `final` set on
  // the last chunk flushes the parsers (except after an abort).
  void step(ChatStreamOutput &output, const std::string &delta,
            const std::vector<std::uint32_t> &emitted_ids, const ChoiceOutput *final);
  // Closes the open items and sends response.{completed,incomplete,failed},
  // then ends the event stream.
  void finish(const ChoiceOutput &final);
  // response.failed for an error raised while streaming, then ends the stream.
  void fail(std::string_view message);
  [[nodiscard]] bool terminated() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qvac_grid::http
