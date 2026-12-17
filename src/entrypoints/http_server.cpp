#include "openai/protocol.h"
#include "openai/serving_responses.h"
#include "qvac_grid/entrypoints/chat_parser_selection.h"
#include "qvac_grid/entrypoints/http_auth.h"
#include "qvac_grid/entrypoints/serving_external_corpus.h"
#include "qvac_grid/entrypoints/serving_hicache_storage.h"
#include "qvac_grid/entrypoints/server_environment.h"
#include "qvac_grid/kernels/triton_specialization.h"

namespace qvac_grid::http {


volatile std::sig_atomic_t shutdown_requested = 0;

extern "C" void request_shutdown(int) { shutdown_requested = 1; }

// SIGQUIT from a failed scheduler process, or from the scheduler processes'
// SubprocessWatchdog: the handler wakes the fatal-exit thread.
int fatal_signal_pipe[2] = {-1, -1};

extern "C" void request_fatal_exit(int) {
  const char byte = 1;
  if (fatal_signal_pipe[1] >= 0)
    (void)!::write(fatal_signal_pipe[1], &byte, 1);
}

// The value of a query parameter (the last one given), unparsed.
std::optional<std::string> query_parameter(std::string_view query, std::string_view name) {
  std::optional<std::string> result;
  while (!query.empty()) {
    const std::size_t end = std::min(query.find('&'), query.size());
    const std::string_view pair = query.substr(0, end);
    const std::size_t equals = pair.find('=');
    if (pair.substr(0, equals) == name)
      result = equals == std::string_view::npos ? std::string() : std::string(pair.substr(equals + 1));
    query.remove_prefix(std::min(end + 1, query.size()));
  }
  return result;
}
thread_local std::string response_headers;
thread_local std::string response_request_id;
thread_local bool sse_started = false;
thread_local bool sse_finished = false;
// A failed transport write can leave an HTTP chunk only partly sent. Never
// append a second response or an SSE error trailer to that incomplete frame.
thread_local bool response_write_failed = false;

void send_all(int socket, std::string_view data) {
  while (!data.empty()) {
    const ssize_t count =
        ::send(socket, data.data(), data.size(), MSG_NOSIGNAL);
    if (count < 0 && errno == EINTR)
      continue;
    if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      // Uvicorn's flow-control drain waits for the client to consume bytes.
      // SO_SNDTIMEO is a wakeup, not a generation failure: cumulative
      // logprob streams can legitimately fill the socket's send buffer.
      pollfd ready{socket, POLLOUT, 0};
      int status;
      do {
        status = ::poll(&ready, 1, 1000);
      } while (status < 0 && errno == EINTR && !shutdown_requested);
      if (!shutdown_requested && status >= 0 &&
          !(ready.revents & (POLLERR | POLLHUP | POLLNVAL)))
        continue;
    }
    if (count <= 0) {
      response_write_failed = true;
      throw std::runtime_error("HTTP client disconnected");
    }
    data.remove_prefix(static_cast<std::size_t>(count));
  }
}
// The handler thread's turn; null on threads that are not request handlers.
thread_local qvac_grid::IntakeTurn *intake_turn = nullptr;
// The same request as the scheduler's count of requests on their way sees it.
thread_local qvac_grid::IngressActivity::Pending *intake_pending = nullptr;
void intake_wait() {
  if (intake_turn)
    intake_turn->wait();
}
void intake_release() {
  if (intake_turn)
    intake_turn->release();
  if (intake_pending)
    intake_pending->release();
}

void write_response(int socket, const Response &response) {
  const std::string header =
      "HTTP/1.1 " + std::to_string(response.status) + ' ' + response.reason +
      "\r\nContent-Type: " + response.content_type +
      "\r\nContent-Length: " +
      std::to_string(response.body.size()) + "\r\n" + response_headers +
      "Connection: close\r\n\r\n";
  send_all(socket, header);
  send_all(socket, response.body);
}

void record_speculative_metrics(HttpMetrics &metrics,
                                const qvac_grid::GenerationResult &result) {
  if (result.spec_verify_ct == 0)
    return;
  metrics.spec_accept_tokens.fetch_add(
      result.spec_num_correct_drafts + result.spec_verify_ct,
      std::memory_order_relaxed);
  metrics.spec_forward_count.fetch_add(result.spec_verify_ct,
                                       std::memory_order_relaxed);
}

// The scheduler's internal state contributes this field to /server_info.  The
// serving benchmark uses its presence to turn each speculative multi-token
// stream delta into per-token ITLs.
std::string server_info_json(const HttpMetrics &metrics, const ServerArgs &options,
                             const qvac_grid::GenerationRuntime &runtime,
                             const qvac_grid::HiCacheStorageConfigView &hicache_storage) {
  // The first scheduler's limits; every attention DP rank resolves the same.
  const auto load = runtime.get_loads().at(0);
  ServerArgs published = options;
  runtime.publish_resolved_server_args(published);
  // The tokenizer-side view after runtime HiCache storage attach/detach.
  hicache_storage.publish(published);
  auto state = qvac_grid::scheduler_internal_state(published, load).object();
  const auto forwards = metrics.spec_forward_count.load(std::memory_order_relaxed);
  if (forwards != 0)
    state["avg_spec_accept_length"] = qvac_grid::json::Value(
        static_cast<double>(metrics.spec_accept_tokens.load(std::memory_order_relaxed)) /
        static_cast<double>(forwards));
  qvac_grid::json::Value::Object scheduler{
      {"status", qvac_grid::json::Value(std::string("ready"))},
      {"max_total_num_tokens", qvac_grid::json::Value(load.max_total_num_tokens)},
      {"max_req_input_len", qvac_grid::json::Value(
          std::min(static_cast<std::int64_t>(options.context_length), load.max_total_num_tokens) - 6)}};
  return qvac_grid::server_info_json(published,
      qvac_grid::json::Value(qvac_grid::json::Value::Array{qvac_grid::json::Value(std::move(state))}),
      qvac_grid::json::Value(std::move(scheduler)));
}

void write_sse_header(int socket) {
  // A partially written SSE header cannot be followed by a fresh HTTP
  // response either. Mark the stream before the first byte is sent.
  sse_started = true;
  send_all(
      socket,
      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: "
      "no-cache\r\n" + response_headers +
      "Connection: close\r\nTransfer-Encoding: "
      "chunked\r\nX-Accel-Buffering: no\r\n\r\n");
}
void write_chunk(int socket, std::string_view data) {
  std::ostringstream length;
  length << std::hex << data.size();
  send_all(socket, length.str());
  send_all(socket, "\r\n");
  send_all(socket, data);
  send_all(socket, "\r\n");
}
void write_sse(int socket, std::string_view json) {
  write_chunk(socket, "data: " + std::string(json) + "\n\n");
}
void finish_sse(int socket) {
  sse_finished = true;
  write_chunk(socket, "data: [DONE]\n\n");
  send_all(socket, "0\r\n\r\n");
}
void finish_sse_events(int socket) {
  sse_finished = true;
  send_all(socket, "0\r\n\r\n");
}
// Answers a failed request: the HTTP error when no stream was started,
// otherwise the endpoint's streaming error chunk followed by [DONE].
void write_failure_response(int socket, const Response &response,
                            std::string_view stream_error_chunk) {
  if (response_write_failed)
    return;
  if (!sse_started) {
    write_response(socket, response);
  } else if (!sse_finished) {
    write_sse(socket, stream_error_chunk);
    finish_sse(socket);
  }
}
bool client_disconnected(int socket) {
  pollfd fd{socket, POLLIN | POLLHUP | POLLERR, 0};
  const int status = ::poll(&fd, 1, 0);
  if (status < 0)
    return errno != EINTR;
  if (status == 0)
    return false;
  if (fd.revents & (POLLHUP | POLLERR | POLLNVAL))
    return true;
  if (fd.revents & POLLIN) {
    char byte;
    return ::recv(socket, &byte, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
  }
  return false;
}

// A connection's request as the intake loop read it, or why it could not.
struct ReceivedRequest {
  std::optional<Request> request;
  std::exception_ptr error;
};

void handle_connection(int client, ReceivedRequest received, std::string_view model,
                       const ServerArgs &options,
                       qvac_grid::NativeTokenizerManager &tokenizer,
                       qvac_grid::NativeDetokenizerManager &detokenizer,
                       const qvac_grid::ServingModelAdapter &serving_adapter,
                       qvac_grid::MultimodalProcessor *mm_processor,
                       qvac_grid::GenerationRuntime &runtime,
                       RuntimeEventRouter &router, HttpMetrics &metrics,
                       std::int64_t vocab_size,
                       std::optional<bool> is_multimodal = std::nullopt,
                       qvac_grid::HiCacheStorageConfigView *hicache_storage_view = nullptr) {
  // The server passes its process-wide view; a standalone call sees the options.
  std::optional<qvac_grid::HiCacheStorageConfigView> local_hicache_storage;
  if (!hicache_storage_view) local_hicache_storage.emplace(options);
  qvac_grid::HiCacheStorageConfigView &hicache_storage =
      hicache_storage_view ? *hicache_storage_view : *local_hicache_storage;
  sse_started = false;
  sse_finished = false;
  response_write_failed = false;
  response_headers.clear();
  response_request_id.clear();
  // The endpoint decides the error body shape once the request line is in;
  // transport/JSON failures before that are request-validation errors.
  std::string request_path;
  const auto is_generate = [&] { return request_path == "/generate"; };
  // /v1/responses errors nest under "error" ({message, type, param, code}),
  // typed by the HTTP status phrase, except that a serving-layer rejection
  // (BadRequestError) is typed invalid_request_error.
  const auto is_responses = [&] { return request_path.starts_with("/v1/responses"); };
  const auto error_out = [&](int status, std::string_view message, std::string_view type) {
    if (!is_responses()) return error_response(status, message, type);
    return Response{status, http_status_phrase(status),
                    responses_error_json(status, message,
                                         type == "BadRequestError" ? std::string("invalid_request_error")
                                                                   : http_status_phrase(status),
                                         std::nullopt)};
  };
  // The error response for a ValueError-class rejection of a parsed request.
  const auto bad_request = [&](std::string_view message) {
    return is_generate()
               ? Response{400, http_status_phrase(400),
                          generate_error_json(message)}
               : error_out(400, message, "BadRequestError");
  };
  // The error chunk that ends a failed stream.
  const auto stream_error_chunk = [&](int status, std::string_view message) {
    return is_generate()
               ? generate_stream_error_json(status, message)
               : streaming_error_json(status, message,
                                      status == 400 ? "BadRequestError"
                                                    : http_status_name(status));
  };
  const auto fail = [&](const Response &response, std::string_view message) {
    metrics.failed_requests.fetch_add(1, std::memory_order_relaxed);
    std::cerr << "qvac_grid_server request " << response_request_id
              << " failed: " << message << '\n';
    try {
      write_failure_response(client, response,
                             stream_error_chunk(response.status, message));
    } catch (...) {
    }
  };
  try {
    const std::string response_id = uuid4_hex();
    response_request_id = response_id;
    response_headers = "X-Request-ID: " + response_id + "\r\n";
    if (received.error)
      std::rethrow_exception(received.error);
    const Request request = std::move(*received.request);
    request_path = request.path;
    // Only the generation routes hand a request to the scheduler in intake
    // order (IntakeTurn); every other route proceeds once the requests
    // before it have.
    if (!(request.method == "POST" &&
          (request.path == "/generate" || request.path == "/v1/completions" ||
           request.path == "/v1/chat/completions" || request.path == "/v1/responses")))
      intake_release();
    metrics.requests.fetch_add(1, std::memory_order_relaxed);
    if (!options.cors_allow_origin.empty())
      response_headers += "Access-Control-Allow-Origin: " +
                          options.cors_allow_origin +
                          "\r\nAccess-Control-Allow-Headers: Authorization, "
                          "Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, "
                          "OPTIONS\r\n";
    const auto authorization = request.headers.find("authorization");
    const auto auth = qvac_grid::decide_request_auth(request.method, request.path,
        authorization == request.headers.end() ? std::string_view{} : authorization->second,
        options.api_key, options.admin_api_key,
        qvac_grid::request_auth_level(request.method, request.path));
    if (!auth.allowed) {
      write_response(client, {auth.error_status_code, http_status_phrase(auth.error_status_code),
          auth.error_status_code == 401 ? "{\"error\":\"Unauthorized\"}" : "{\"error\":\"Forbidden\"}"});
      metrics.failed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (request.method == "OPTIONS") {
      write_response(client, {204, "No Content", ""});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if ((request.method == "GET" || request.method == "POST") &&
        request.path == "/flush_cache") {
      // Optional `timeout` query parameter in seconds (default 0, at least
      // 0): 200 once the idle scheduler flushed, 400 with the scheduler's
      // message (or "Flush cache failed.") otherwise. A bad timeout fails
      // query validation.
      double timeout_s = 0.0;
      if (const std::optional<std::string> value = query_parameter(request.query, "timeout")) {
        std::size_t consumed = 0;
        bool parsed = false;
        try {
          timeout_s = std::stod(*value, &consumed);
          parsed = consumed == value->size() && std::isfinite(timeout_s);
        } catch (const std::exception &) {
        }
        if (!parsed || timeout_s < 0.0) {
          // A query-validation error: a 400 error body of type "Bad Request"
          // with pydantic-style errors.
          const std::string input = "'" + *value + "'";
          const std::string message =
              parsed ? "[{'type': 'greater_than_equal', 'loc': ('query', 'timeout'), 'msg': "
                       "'Input should be greater than or equal to 0', 'input': " +
                           input + ", 'ctx': {'ge': 0.0}}]"
                     : "[{'type': 'float_parsing', 'loc': ('query', 'timeout'), 'msg': "
                       "'Input should be a valid number, unable to parse string as a number', "
                       "'input': " + input + "}]";
          write_response(client, error_response(400, message, "Bad Request"));
          metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
          return;
        }
      }
      const std::optional<qvac_grid::FlushCacheResult> flushed = runtime.flush_cache(timeout_s);
      if (flushed && flushed->success && mm_processor) mm_processor->clear_preprocess_cache();
      if (flushed && flushed->success)
        write_response(
            client, {200, "OK",
                     "Cache flushed.\nPlease check backend logs for more "
                     "details. (When there are running or waiting requests, "
                     "the operation will not be performed.)\n",
                     "text/plain; charset=utf-8"});
      else
        write_response(client, {400, "Bad Request",
                                !flushed ? "Flush cache is not supported by "
                                           "this model's runtime.\n"
                                : flushed->message.empty() ? "Flush cache failed.\n"
                                                           : flushed->message,
                                "text/plain; charset=utf-8"});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (request.method == "GET" && request.path == "/get_hicache_l3_cache_layout") {
      ServerArgs published = options;
      runtime.publish_resolved_server_args(published);
      write_response(client, {200, "OK", qvac_grid::hicache_l3_cache_layout_json(published, hicache_storage)});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (qvac_grid::is_hicache_storage_route(request.path)) {
      if (auto result = qvac_grid::serve_hicache_storage(request.method, request.path, request.body,
              !options.admin_api_key.empty(), runtime, hicache_storage)) {
        write_response(client, {result->status, http_status_phrase(result->status), std::move(result->body),
                                std::move(result->content_type)});
        metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      response_headers += std::string("Allow: ") +
          (request.path == "/hicache/storage-backend/clear" ? "POST" : "GET, PUT, DELETE") + "\r\n";
      write_response(client, error_response(405, "Method Not Allowed", "MethodNotAllowedError"));
      metrics.failed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (request.method == "GET" && request.path == "/health") {
      if (runtime.healthy())
        write_response(client, {200, "OK", "{\"status\":\"ok\"}"});
      else
        write_response(client,
                       {503, "Service Unavailable",
                        "{\"status\":\"unhealthy\",\"error\":\"" +
                            json_escape(runtime.failure_reason()) + "\"}"});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (request.method == "GET" && request.path == "/ready") {
      if (shutdown_requested == 0 && runtime.ready())
        write_response(client,
                       {200, "OK", "{\"status\":\"ready\"}"});
      else
        write_response(client,
                       {503, "Service Unavailable",
                        "{\"status\":\"unavailable\",\"error\":\"" +
                            json_escape(runtime.failure_reason()) + "\"}"});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (request.method == "GET" && request.path == "/health_generate") {
      const bool generated =
          shutdown_requested == 0 && runtime.ready() &&
          runtime.generation_healthy(std::chrono::seconds(20));
      if (generated)
        write_response(client,
                       {200, "OK", "{\"status\":\"generated\"}"});
      else
        write_response(
            client,
            {503, "Service Unavailable",
             "{\"status\":\"unavailable\",\"error\":\"" +
                 json_escape(runtime.healthy()
                                 ? "bounded generation probe did not complete"
                                 : runtime.failure_reason()) +
                 "\"}"});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (request.method == "GET" && (request.path == "/get_load" || request.path == "/v1/loads")) {
      const auto response = qvac_grid::serve_get_loads(runtime, options, request.query);
      write_response(client, {response.status, http_status_phrase(response.status), response.body, response.content_type});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (options.enable_metrics && request.method == "GET" && request.path == "/metrics") {
      write_response(client,
                     {200, "OK", runtime.prometheus_metrics(),
                      "text/plain; version=0.0.4; charset=utf-8"});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (request.method == "GET" && (request.path == "/server_info" || request.path == "/get_server_info")) {
      write_response(client, {200, "OK", server_info_json(metrics, options, runtime, hicache_storage)});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const bool openai_post_route =
        request.path == "/v1/completions" ||
        request.path == "/v1/chat/completions" || request.path == "/v1/responses";
    const bool json_post_route =
        request.path == "/generate" || openai_post_route ||
        request.path == "/v1/tokenize" || request.path == "/v1/detokenize" ||
        request.path == "/tokenize" || request.path == "/detokenize" ||
        request.path == "/abort_request";
    if (request.method == "POST" && json_post_route) {
      const auto content_type = request.headers.find("content-type");
      std::string media_type =
          content_type == request.headers.end()
              ? std::string()
              : lower_ascii(content_type->second);
      if (const std::size_t parameter = media_type.find(';');
          parameter != std::string::npos)
        media_type.resize(parameter);
      while (!media_type.empty() &&
             (media_type.back() == ' ' || media_type.back() == '\t'))
        media_type.pop_back();
      if (media_type != "application/json") {
        write_response(
            client,
            error_out(
                400,
                "generation endpoints require Content-Type: "
                "application/json",
                "BadRequestError"));
        metrics.failed_requests.fetch_add(1, std::memory_order_relaxed);
        return;
      }
    }
    const auto method_not_allowed = [&](std::string_view allow) {
      response_headers += "Allow: " + std::string(allow) + "\r\n";
      write_response(
          client,
          error_out(405, "Method Not Allowed", "MethodNotAllowedError"));
      metrics.failed_requests.fetch_add(1, std::memory_order_relaxed);
    };
    if (request.path == "/flush_cache" && request.method != "GET" && request.method != "POST") {
      method_not_allowed("GET, POST");
      return;
    }
    if ((request.path == "/health" || request.path == "/ready" ||
         request.path == "/health_generate" || (request.path == "/metrics" && options.enable_metrics) ||
         request.path == "/get_load" || request.path == "/v1/loads" || request.path == "/list_external_corpora" ||
         request.path == "/server_info" || request.path == "/get_server_info" ||
         request.path == "/get_model_info" || request.path == "/model_info" ||
         (request.path == "/v1/models" || request.path.starts_with("/v1/models/"))) &&
        request.method != "GET") {
      method_not_allowed("GET");
      return;
    }
    if (request.path == "/generate" && request.method != "POST" &&
        request.method != "PUT") {
      method_not_allowed("POST, PUT");
      return;
    }
    if ((openai_post_route || request.path == "/v1/tokenize" ||
         request.path == "/v1/detokenize" || request.path == "/tokenize" ||
         request.path == "/detokenize" || request.path == "/abort_request" ||
         request.path == "/add_external_corpus" || request.path == "/remove_external_corpus") &&
        request.method != "POST") {
      method_not_allowed("POST");
      return;
    }
    // retrieve_responses / cancel_responses need the response store, which
    // this server does not keep.
    const std::string_view responses_tail =
        request.path.starts_with("/v1/responses/") ? std::string_view(request.path).substr(14)
                                                   : std::string_view();
    const bool responses_cancel = responses_tail.ends_with("/cancel") &&
                                  responses_tail.size() > 7 &&
                                  responses_tail.substr(0, responses_tail.size() - 7).find('/') ==
                                      std::string_view::npos;
    const bool responses_retrieve = !responses_tail.empty() &&
                                    responses_tail.find('/') == std::string_view::npos;
    if ((responses_retrieve && request.method != "GET") ||
        (responses_cancel && request.method != "POST")) {
      method_not_allowed(responses_retrieve ? "GET" : "POST");
      return;
    }
    if (responses_retrieve || responses_cancel) {
      write_response(client, {400, http_status_phrase(400),
                              responses_error_json(
                                  400,
                                  "Response store is disabled. Stateful Responses require "
                                  "--enable-response-store on a standalone server; response "
                                  "storage is unavailable in PD mode.",
                                  "invalid_request_error", "response_id")});
      metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (request.path == "/get_model_info" || request.path == "/model_info")
      write_response(client, {200, "OK", qvac_grid::model_info_json(options)});
    else if (request.path == "/add_external_corpus" || request.path == "/remove_external_corpus" || request.path == "/list_external_corpora") {
      const auto result = qvac_grid::serve_external_corpus(request.path,
          request.path == "/list_external_corpora" ? qvac_grid::json::Value() : qvac_grid::json::parse(request.body), runtime);
      write_response(client, {result.status, result.status == 200 ? "OK" : "Bad Request", qvac_grid::http_json::serialize_json(result.body)});
    } else if (request.path == "/abort_request") {
      qvac_grid::serve_abort_request(qvac_grid::json::parse(request.body),
          [&](std::string_view rid, bool all) { runtime.abort_request(rid, all); });
      write_response(client, {200, "OK", "", ""});
    } else if (request.path == "/v1/tokenize" || request.path == "/v1/detokenize" ||
               request.path == "/tokenize" || request.path == "/detokenize") {
      write_response(client, serve_tokenize(request, tokenizer, serving_adapter,
          options, response_id, vocab_size));
    } else if (request.method == "GET" && request.path == "/v1/models")
      write_response(client, {200, "OK", "{\"object\":\"list\",\"data\":[" +
          qvac_grid::model_card_json(model, options.context_length,
              static_cast<std::int64_t>(unix_seconds_realtime())) + "]}"});
    else if (request.method == "GET" && request.path.starts_with("/v1/models/")) {
      // ASGI supplies decoded URL path segments (including slashes).
      const auto encoded = std::string_view(request.path).substr(11);
      std::string name;
      for (std::size_t i = 0; i < encoded.size(); ++i) {
        unsigned value = 0;
        if (encoded[i] == '%' && i + 2 < encoded.size()) {
          const auto result = std::from_chars(encoded.data() + i + 1, encoded.data() + i + 3, value, 16);
          if (result.ec == std::errc{} && result.ptr == encoded.data() + i + 3) {
            name += static_cast<char>(value); i += 2; continue;
          }
        }
        name += encoded[i];
      }
      if (name == model)
        write_response(client, {200, "OK", qvac_grid::model_card_json(model, options.context_length,
            static_cast<std::int64_t>(unix_seconds_realtime()))});
      else
        write_response(client, {404, "Not Found", "{\"error\":{\"message\":" +
            quoted_json("The model '" + name + "' does not exist") +
            ",\"type\":\"invalid_request_error\",\"param\":\"model\",\"code\":\"model_not_found\"}}"});
    }
    else if ((request.path == "/generate" &&
              (request.method == "POST" || request.method == "PUT")) ||
             (request.method == "POST" && openai_post_route)) {
      RequestCapabilities capabilities{runtime.supports_input_logprobs(),
                              runtime.supports_prefill_only(),
                              (options.sampling_defaults == "model"),
                              qvac_grid::ChatParsers{options.reasoning_parser,
                                                     options.tool_call_parser},
                              false,
                              options.speculative_algorithm == "EAGLE"
                                  ? static_cast<std::uint32_t>(std::max(
                                        options.speculative_eagle_topk * options.speculative_num_steps,
                                        options.speculative_num_draft_tokens))
                                  : 0,
                              mm_processor,
                              !options.speculative_algorithm.empty() && options.speculative_algorithm!="none",
                              serving_adapter.image_speculative_mode(options.speculative_algorithm),
                              is_multimodal,
                              options.max_batch_reqs_per_http_req,
                              static_cast<std::int64_t>(options.dp_size * options.attn_dp_size)};
      capabilities.served_model_name = std::string(model);
      auto generation = parse_generation_request(
          request, tokenizer, serving_adapter, response_id,
          options.context_length, vocab_size, std::move(capabilities));
      metrics.generation_requests.fetch_add(1, std::memory_order_relaxed);
      if (generation.candidate_count == 1 && generation.batch_items.empty())
        serve_generation(client, std::move(generation), model, runtime, router,
                         detokenizer, metrics, options);
      else
        serve_multiple_generation(client, std::move(generation), model,
                                  runtime, router, detokenizer, metrics, options);
    } else
      // Starlette's default 404 for an unrouted path.
      write_response(client, {404, "Not Found", "{\"detail\":\"Not Found\"}"});
    metrics.completed_requests.fetch_add(1, std::memory_order_relaxed);
  } catch (const ResponsesHttpError &error) {
    fail({error.status(), http_status_phrase(error.status()),
          responses_error_json(error.status(), error.what(), error.type(), error.param())},
         error.what());
  } catch (const GenerationHttpError &error) {
    // A 400 abort (a request the scheduler refused) renders as any bad
    // request; a 5xx abort renders with the status code as its type.
    metrics.failed_requests.fetch_add(1, std::memory_order_relaxed);
    std::cerr << "qvac_grid_server request " << response_request_id
              << " failed: " << error.what() << '\n';
    if (!error.response_already_written()) {
      try {
        write_failure_response(
            client,
            error.status() == 400
                ? bad_request(error.what())
                : error_out(error.status(), error.what(),
                            std::to_string(error.status())),
            stream_error_chunk(error.status(), error.what()));
      } catch (...) {
      }
    }
  } catch (const std::invalid_argument &error) {
    // Before the request line is parsed these are transport-level rejections
    // (type "Bad Request"); afterwards they are the serving layer's bad
    // requests.
    fail(request_path.empty()
             ? error_response(400, error.what(), http_status_phrase(400))
             : bad_request(error.what()),
         error.what());
  } catch (const std::out_of_range &error) {
    fail(bad_request(error.what()), error.what());
  } catch (const std::exception &error) {
    const std::string_view message(error.what());
    const bool malformed = message.starts_with("JSON ") ||
                           message.starts_with("Missing JSON") ||
                           message.starts_with("Expected JSON") ||
                           message.starts_with("Malformed HTTP") ||
                           message.starts_with("Incomplete HTTP") ||
                           message.starts_with("HTTP body") ||
                           message.starts_with("HTTP header") ||
                           message.starts_with("HTTP request");
    const bool impossible_request =
        message.find("can never fit in the configured KV pool") !=
        std::string_view::npos;
    const bool resource = message.find("out of memory") != std::string_view::npos ||
                          message.find("exhausted") != std::string_view::npos ||
                          message.find("cannot fit") != std::string_view::npos;
    if (malformed)
      // A malformed request: 400, typed by the HTTP status phrase.
      fail(error_out(400, message, http_status_phrase(400)), message);
    else if (impossible_request)
      fail(bad_request(message), message);
    else if (resource)
      fail(error_out(503, message, "503"), message);
    else
      // Anything else is an internal server error.
      fail(error_out(500, "Internal server error: " + std::string(message),
                     "InternalServerError"),
           message);
  }
}

// Kernel prewarm: after the warmup request, one short wave per running-batch
// size class, each wave admitted as one batch. Decode and speculative steps
// launch run-time compiled kernels whose keys follow the batch size
// (graph-input staging, commit and state scatter) through Triton's count
// classes; without the prewarm each would compile at the first served batch
// that reaches it.
void warm_running_batch_sizes(qvac_grid::GenerationRuntime &runtime,
                              const qvac_grid::ServingModelAdapter &adapter,
                              const std::filesystem::path &model,
                              qvac_grid::NativeTokenizerManager &tokenizer,
                              bool cacheable) {
  std::int64_t max_running = 0;
  try {
    const auto loads = runtime.get_loads();
    if (loads.empty()) return;
    max_running = loads.front().max_running_requests;
  } catch (const std::runtime_error &) {
    return;  // the runtime reports no scheduler limits
  }
  const auto prompt = adapter.process_server_warmup_request(model, tokenizer, false).prompt_token_ids;
  const auto start = std::chrono::steady_clock::now();
  const auto sizes = qvac_grid::triton_count_class_values(max_running);
  for (const std::int64_t size : sizes) {
    std::vector<qvac_grid::GenerationRequest> wave(static_cast<std::size_t>(size));
    for (auto &request : wave) {
      request.request_id = uuid4_hex();
      request.prompt_token_ids = prompt;
      request.cacheable = cacheable;
      // One token from prefill and one decode or verify step.
      request.max_new_tokens = 2;
      request.sampling.temperature = 0.0F;
      request.sampling.ignore_eos = true;
    }
    for (const auto &id : runtime.submit_token_ids_batch(std::move(wave))) {
      const auto result = runtime.wait(id);
      if (!runtime.healthy() || !result.finish_reason ||
          result.finish_reason->kind == qvac_grid::GenerationFinishReasonKind::Abort ||
          result.finish_reason->kind == qvac_grid::GenerationFinishReasonKind::Error)
        throw std::runtime_error("server warmup failed before readiness");
    }
  }
  std::cerr << "server warmup: " << sizes.size() << " batch sizes up to " << max_running << " in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
            << " s" << std::endl;
}

} // namespace qvac_grid::http


int main(int argc, char **argv) {
  using namespace qvac_grid::http;
  try {
    ServerArgs options = parse_server_args(argc, argv);
    qvac_grid::resolve_server_args(options);
    qvac_grid::HiCacheStorageConfigView hicache_storage_view(options);
    const auto publish_timeout = [](const char *name, double seconds) {
      const std::string value = std::to_string(seconds);
      if (::setenv(name, value.c_str(), 1) != 0)
        throw std::runtime_error(std::string("Could not set ") + name);
    };
    publish_timeout("SGLANG_REQ_WAITING_TIMEOUT",
                    options.request_waiting_timeout_seconds);
    publish_timeout("SGLANG_REQ_RUNNING_TIMEOUT",
                    options.request_running_timeout_seconds);
    publish_timeout("QVAC_GRID_STREAM_IDLE_TIMEOUT",
                    options.stream_idle_timeout_seconds);
    qvac_grid::configure_server_environment();
    std::signal(SIGINT, request_shutdown);
    std::signal(SIGTERM, request_shutdown);
    std::signal(SIGPIPE, SIG_IGN);
    if (::pipe2(fatal_signal_pipe, O_CLOEXEC) != 0)
      throw std::runtime_error("Could not create the fatal-signal pipe");
    std::signal(SIGQUIT, request_fatal_exit);
    const std::string architecture = qvac_grid::resolve_architecture(
        options.model_path, options.artifact_directory);
    auto serving_adapter =
        qvac_grid::make_serving_model_adapter(architecture, options.model_path);
    serving_adapter->configure_chat_template(options.model_path, options.chat_template,
        options.default_chat_template_kwargs);
    // --reasoning-parser / --tool-call-parser: a registered name, `auto`
    // or unset (detected from the chat template or the architecture), or
    // `none` (raw output). Names no parser is registered under are refused
    // before the weights load.
    const auto parsers = qvac_grid::select_chat_parsers(
        options.reasoning_parser, options.tool_call_parser, [&] {
          return qvac_grid::chat_parser_detection_inputs(options.model_path, *serving_adapter,
                                                         !options.chat_template.empty());
        });
    for (const auto &line : parsers.log) std::cerr << line << '\n';
    qvac_grid::validate_chat_parsers({parsers.reasoning_parser, parsers.tool_call_parser});
    serving_adapter->validate_parsers(parsers.reasoning_parser, parsers.tool_call_parser);
    // The scheduler, request handling and /server_info see the effective
    // parsers.
    options.reasoning_parser = parsers.reasoning_parser;
    options.tool_call_parser = parsers.tool_call_parser;
    options.chat_parsers = qvac_grid::chat_parser_selection_json(parsers);
    qvac_grid::ModelRuntimeContext runtime_context = make_runtime_context(options);
    runtime_context.watchdog_timeout = options.watchdog_timeout;
    auto runtime_instance = qvac_grid::make_generation_runtime(runtime_context);
    if (runtime_instance.architecture != architecture)
      throw std::logic_error("runtime architecture " + runtime_instance.architecture +
                             " differs from the resolved " + architecture);
    // server_args: served_model_name defaults to --model-path as given.
    const std::string model_name =
        options.served_model_name.empty() ? options.model_path.string()
                                          : options.served_model_name;
    const std::int64_t vocab_size = read_vocab_size(options.model_path);
    enable_cache_report = options.enable_cache_report;
    qvac_grid::NativeTokenizerManager tokenizer(options.model_path);
    qvac_grid::NativeDetokenizerManager detokenizer(options.model_path);
    const auto media_config = qvac_grid::ModelConfig::from_model_directory(options.model_path);
    const bool is_multimodal = media_config.has_image_tokens && !media_config.language_model_only &&
        !options.language_model_only;
    auto mm_processor=serving_adapter->create_multimodal_processor(options);
    if (options.enable_multimodal.value_or(false) && !mm_processor)
      throw std::invalid_argument("--enable-multimodal: selected model/configuration has no qualified image serving path");
    std::unique_ptr<qvac_grid::GenerationRuntime> runtime =
        std::move(runtime_instance.runtime);
    if (!options.skip_server_warmup &&
        (serving_adapter->replays_server_warmup() || mm_processor)) {
      qvac_grid::GenerationRequest warmup;
      warmup.request_id = uuid4_hex();
      auto envelope = serving_adapter->process_server_warmup_request(
          options.model_path, tokenizer, mm_processor != nullptr);
      warmup.prompt_token_ids = std::move(envelope.prompt_token_ids);
      if (mm_processor && envelope.image_data.empty())
        throw std::invalid_argument("image startup warmup requires actual image media");
      if (!envelope.image_data.empty()) {
        if (!mm_processor)
          throw std::invalid_argument("image startup warmup has no qualified multimodal processor");
        warmup.mm_inputs = mm_processor->process(warmup.prompt_token_ids, envelope.image_data);
        warmup.prompt_token_ids.assign(warmup.mm_inputs->input_ids.begin(), warmup.mm_inputs->input_ids.end());
      }
      warmup.max_new_tokens = 8;
      warmup.sampling.temperature = 0.0F;
      (void)runtime->submit_token_ids(warmup);
      const auto result = runtime->wait(warmup.request_id);
      if (!runtime->healthy() || !result.finish_reason ||
          result.finish_reason->kind == qvac_grid::GenerationFinishReasonKind::Abort ||
          result.finish_reason->kind == qvac_grid::GenerationFinishReasonKind::Error)
        throw std::runtime_error("server warmup failed before readiness");
      std::cerr << "server warmup: " << warmup.prompt_token_ids.size()
                << " prompt tokens, " << envelope.image_data.size() << " images" << std::endl;
      // The synthetic waves' draft KV can depend on the continuation, so
      // don't publish it to L3.
      const bool persistent_draft = options.hicache_storage_backend &&
          !options.speculative_algorithm.empty() && options.speculative_algorithm != "none";
      qvac_grid::http::warm_running_batch_sizes(*runtime, *serving_adapter, options.model_path,
                                                tokenizer, !persistent_draft);
    }
    RuntimeEventRouter router(*runtime);

    const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0)
      throw std::runtime_error("Could not create TCP socket");
    int reuse = 1;
    ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<std::uint16_t>(options.port));
    ::inet_pton(AF_INET, options.host.c_str(), &address.sin_addr);
    if (::bind(listener, reinterpret_cast<sockaddr *>(&address),
               sizeof(address)) != 0) {
      ::close(listener);
      throw std::runtime_error("Could not bind HTTP listener: " +
                               std::string(std::strerror(errno)));
    }
    if (::listen(listener, 128) != 0) {
      ::close(listener);
      throw std::runtime_error("Could not listen on HTTP socket");
    }
    std::cout << "QVAC Grid server listening on http://" << options.host << ':'
              << options.port << std::endl;

    std::mutex active_mutex;
    std::condition_variable active_condition;
    std::size_t active = 0;
    std::size_t queued = 0;
    // The launch-phase SIGQUIT handler: a child failed, so the process tree
    // goes, once the requests in flight have failed and their responses are
    // written (bounded).
    std::thread([&] {
      char byte = 0;
      while (::read(fatal_signal_pipe[0], &byte, 1) < 0 && errno == EINTR) {
      }
      std::cerr << "Received sigquit from a child process. It usually means the child failed."
                << std::endl;
      shutdown_requested = 1;
      qvac_grid::kill_scheduler_processes(std::chrono::seconds(30));
      {
        std::unique_lock lock(active_mutex);
        active_condition.wait_for(lock, std::chrono::seconds(5), [&] { return active == 0; });
      }
      std::_Exit(1);
    }).detach();
    // Keep one bounded socket slot beyond the configured request budget so a
    // health probe can still be parsed while every data-plane slot is held by
    // a slow partial client. The connection remains subject to the one-second
    // read timeout, so arbitrary traffic cannot make this reserve unbounded.
    const std::size_t admission_limit =
        options.maximum_http_requests == 0
            ? 0
            : static_cast<std::size_t>(options.maximum_http_requests) + 1;
    HttpMetrics metrics;
    std::uint32_t accepted = 0;
    // The HTTP event loop: connections are read as their bytes arrive, and a
    // request is handed on once complete, in the order the loop sees requests
    // complete (ready connections in accept order). Handlers then reach the
    // scheduler in that order (IntakeSequencer).
    qvac_grid::IntakeSequencer intake;
    struct Receiving {
      int client = -1;
      bool start_now = true;
      std::string data;
      qvac_grid::IngressActivity::Pending pending;
    };
    std::vector<Receiving> receiving;  // accept order
    const auto ingress_activity = runtime->ingress_activity();
    const auto dispatch = [&](int client, bool start_now, ReceivedRequest received,
                              qvac_grid::IngressActivity::Pending pending) {
      // An admitted request takes its intake number now; a queued one when
      // it starts (it holds no handler slot until then).
      const std::optional<std::uint64_t> ticket =
          start_now ? std::optional<std::uint64_t>(intake.issue()) : std::nullopt;
      std::thread([&, client, start_now, ticket,
                   received = std::move(received), pending = std::move(pending)]() mutable {
        std::optional<std::uint64_t> turn_ticket = ticket;
        if (!start_now) {
          std::unique_lock lock(active_mutex);
          const bool admitted = active_condition.wait_for(
              lock,
              std::chrono::duration<double>(
                  options.request_waiting_timeout_seconds),
              [&] {
                return active < admission_limit ||
                       shutdown_requested != 0;
              });
          --queued;
          if (!admitted || shutdown_requested != 0 ||
              active >= admission_limit) {
            lock.unlock();
            metrics.rejected_requests.fetch_add(1, std::memory_order_relaxed);
            try {
              response_headers = "Retry-After: 1\r\n";
              write_response(
                  client,
                  error_response(429,
                                 "Server request concurrency limit reached",
                                 "429"));
            } catch (const std::exception &) {
            }
            ::close(client);
            active_condition.notify_all();
            return;
          }
          ++active;
          metrics.active_requests.fetch_add(1, std::memory_order_relaxed);
          turn_ticket = intake.issue();
        }
        {
          qvac_grid::IntakeTurn turn(intake, *turn_ticket);
          intake_turn = &turn;
          intake_pending = &pending;
          handle_connection(client, std::move(received), model_name, options,
                            tokenizer, detokenizer, *serving_adapter, mm_processor.get(), *runtime,
                            router, metrics, vocab_size, is_multimodal, &hicache_storage_view);
          intake_turn = nullptr;
          intake_pending = nullptr;
          pending.release();
        }
        ::close(client);
        {
          std::lock_guard lock(active_mutex);
          --active;
          metrics.active_requests.fetch_sub(1, std::memory_order_relaxed);
        }
        active_condition.notify_all();
      }).detach();
    };
    while (shutdown_requested == 0) {
      const bool accepting = options.maximum_connections == 0 ||
                             accepted < options.maximum_connections;
      if (!accepting && receiving.empty())
        break;
      std::vector<pollfd> polls;
      if (accepting)
        polls.push_back({listener, POLLIN, 0});
      for (const Receiving &connection : receiving)
        polls.push_back({connection.client, POLLIN, 0});
      const int poll_result = ::poll(polls.data(), static_cast<nfds_t>(polls.size()),
                                     receiving.empty() ? 250 : 50);
      if (poll_result < 0 && errno == EINTR)
        continue;
      if (poll_result < 0) {
        for (const Receiving &connection : receiving)
          ::close(connection.client);
        ::close(listener);
        throw std::runtime_error("HTTP listener poll failed");
      }
      if (shutdown_requested != 0)
        break;
      // The connections already receiving, in accept order.
      const std::size_t first = accepting ? 1 : 0;
      std::vector<Receiving> still_receiving;
      for (std::size_t index = 0; index < receiving.size(); ++index) {
        Receiving &connection = receiving[index];
        bool closed = false;
        bool arrived = false;
        if (polls[first + index].revents != 0) {
          char chunk[65536];
          for (;;) {
            const ssize_t count =
                ::recv(connection.client, chunk, sizeof(chunk), MSG_DONTWAIT);
            if (count > 0) {
              connection.data.append(chunk, static_cast<std::size_t>(count));
              arrived = true;
              continue;
            }
            if (count < 0 && errno == EINTR)
              continue;
            closed = count == 0 || (errno != EAGAIN && errno != EWOULDBLOCK);
            break;
          }
        }
        // No idle bound while the peer is connected: many large uploads
        // sharing one link can each stall for minutes while the others send.
        // TCP keepalive (configure_http_tcp_socket) drops vanished peers.
        // Parsing restarts from the first byte: wait until a Content-Length
        // body can be complete.
        const std::optional<std::size_t> expected =
            closed ? std::nullopt : buffered_request_size(connection.data);
        if ((!arrived && !closed) || (expected && connection.data.size() < *expected)) {
          still_receiving.push_back(std::move(connection));
          continue;
        }
        ReceivedRequest received;
        try {
          received.request = parse_buffered_request(connection.data, closed,
                                                     options.maximum_request_bytes);
        } catch (...) {
          received.error = std::current_exception();
        }
        if (received.request || received.error)
          dispatch(connection.client, connection.start_now, std::move(received),
                   std::move(connection.pending));
        else
          still_receiving.push_back(std::move(connection));
      }
      receiving = std::move(still_receiving);
      if (!accepting || (polls[0].revents & POLLIN) == 0)
        continue;
      const int client = ::accept(listener, nullptr, nullptr);
      if (client < 0 && errno == EINTR)
        continue;
      if (client < 0) {
        for (const Receiving &connection : receiving)
          ::close(connection.client);
        ::close(listener);
        throw std::runtime_error("HTTP accept failed");
      }
      try {
        qvac_grid::configure_http_tcp_socket(client);
      } catch (...) {
        ::close(client);
        for (const Receiving &connection : receiving)
          ::close(connection.client);
        ::close(listener);
        throw;
      }
      const timeval receive_timeout{1, 0};
      const double write_timeout_seconds =
          std::max(options.stream_idle_timeout_seconds, 1.0);
      const timeval send_timeout{
          static_cast<time_t>(write_timeout_seconds),
          static_cast<suseconds_t>(
              (write_timeout_seconds -
               static_cast<time_t>(write_timeout_seconds)) *
              1'000'000)};
      (void)::setsockopt(client, SOL_SOCKET, SO_RCVTIMEO,
                         &receive_timeout, sizeof(receive_timeout));
      (void)::setsockopt(client, SOL_SOCKET, SO_SNDTIMEO,
                         &send_timeout, sizeof(send_timeout));
      ++accepted;
      bool start_now = true;
      {
        std::lock_guard lock(active_mutex);
        if (admission_limit != 0 && active >= admission_limit) {
          if (queued >= options.maximum_http_requests) {
            metrics.rejected_requests.fetch_add(1, std::memory_order_relaxed);
            try {
              response_headers = "Retry-After: 1\r\n";
              write_response(
                  client,
                  error_response(429,
                                 "Server request concurrency limit reached",
                                 "429"));
            } catch (const std::exception &) {
            }
            ::close(client);
            continue;
          }
          ++queued;
          start_now = false;
        } else {
          ++active;
          metrics.active_requests.fetch_add(1, std::memory_order_relaxed);
        }
      }
      // A request that has to queue for a handler is not on its way yet.
      receiving.push_back({client, start_now, {},
                           start_now ? qvac_grid::IngressActivity::Pending(ingress_activity)
                                     : qvac_grid::IngressActivity::Pending()});
    }
    for (const Receiving &connection : receiving)
      ::close(connection.client);
    ::close(listener);
    active_condition.notify_all();
    std::unique_lock lock(active_mutex);
    active_condition.wait(lock, [&] { return active == 0 && queued == 0; });
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Server failed: " << error.what() << '\n';
    return 1;
  }
}
