"""The DeepSeek V4 chat-API corpus: requests whose prompt rendering and output
parsing go through deepseek-recipe. deepseek_chat_recipe_golden.py runs each
case through SGLang and writes the golden file the CTest compares against;
deepseek_chat_render_parity.py runs the same cases live against this server's
prompt dump."""
import copy

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get weather in a city",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"},
        "metric": {"type": "boolean"}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search", "description": "Search the web — \"quoted\"",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "number", "default": 1.0}}}}}
NO_PARAMS = {"type": "function", "function": {"name": "ping"}}
TOOLS = [WEATHER, SEARCH, NO_PARAMS]


def msg(role, content=None, **extra):
    message = {"role": role}
    if content is not None:
        message["content"] = content
    message.update(extra)
    return message


def call(name, arguments, call_id):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


def user(text):
    return msg("user", text)


THINK = {"chat_template_kwargs": {"thinking": True}}
TWO_CALLS = msg("assistant", "Checking both.", reasoning_content="need data",
                tool_calls=[call("get_weather", '{"city": "Rome", "days": 2}', "call_b"),
                            call("search", '{"query": "rome weather", "limit": 3}', "call_a")])
RESULT_B = msg("tool", "weather: sunny", tool_call_id="call_b")
RESULT_A = msg("tool", '{"hits": 24}', tool_call_id="call_a")
ROUNDTRIP = [user("Weather and search."), TWO_CALLS, RESULT_B, RESULT_A]


def render_cases():
    """(name, env, request) for the prompt-rendering half of the corpus."""
    cases = []

    def add(name, request, env=None):
        cases.append((name, env or {}, request))

    def both(name, request, env=None):
        add(name + "_chat", copy.deepcopy(request), env)
        thinking = copy.deepcopy(request)
        thinking.setdefault("chat_template_kwargs", {})["thinking"] = True
        add(name + "_think", thinking, env)

    # Thinking with and without an explicit effort; every tier.
    both("plain", {"messages": [user("Hi")]})
    both("system", {"messages": [msg("system", "Be terse."), user("Hi")]})
    for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"):
        both(f"effort_{effort}", {"messages": [user("Hi")], "reasoning_effort": effort})
    both("effort_numeric", {"messages": [user("Hi")], "reasoning_effort": 0.5})
    both("effort_numeric_string", {"messages": [user("Hi")], "reasoning_effort": "30"})
    both("effort_float_string", {"messages": [user("Hi")], "reasoning_effort": "0.25"})
    both("effort_unknown_tier", {"messages": [user("Hi")], "reasoning_effort": "extreme"})
    add("effort_bool", {"messages": [user("Hi")], "reasoning_effort": True})
    add("kwargs_effort_override", {"messages": [user("Hi")], "reasoning_effort": "low",
                                   "chat_template_kwargs": {"thinking": True,
                                                            "reasoning_effort": "max"}})
    add("kwargs_effort_numeric", {"messages": [user("Hi")],
                                  "chat_template_kwargs": {"thinking": True,
                                                           "reasoning_effort": 5}})
    add("kwargs_thinking_false_effort_high", {
        "messages": [user("Hi")], "reasoning_effort": "high",
        "chat_template_kwargs": {"thinking": False}})
    add("kwargs_thinking_truthy_int", {"messages": [user("Hi")],
                                       "chat_template_kwargs": {"thinking": 1}})
    add("kwargs_thinking_null", {"messages": [user("Hi")],
                                 "chat_template_kwargs": {"thinking": None}})
    add("reasoning_object_enabled", {"messages": [user("Hi")], "reasoning": {"enabled": True}})
    add("reasoning_object_effort", {"messages": [user("Hi")], "reasoning": {"effort": "max"},
                                    **copy.deepcopy(THINK)})
    add("env_default_thinking", {"messages": [user("Hi")]}, {"SGLANG_DEFAULT_THINKING": "1"})
    add("env_effort_max", {"messages": [user("Hi")]},
        {"SGLANG_DSV4_REASONING_EFFORT": "max", "SGLANG_DEFAULT_THINKING": "true"})
    add("env_effort_low_request_none", {"messages": [user("Hi")], "reasoning_effort": "none",
                                        **copy.deepcopy(THINK)},
        {"SGLANG_DSV4_REASONING_EFFORT": "low"})
    add("env_effort_request_wins", {"messages": [user("Hi")], "reasoning_effort": "high",
                                    **copy.deepcopy(THINK)},
        {"SGLANG_DSV4_REASONING_EFFORT": "max"})

    # Multi-turn history, reasoning history and its dropping.
    both("multi_turn", {"messages": [user("What is 2+2?"), msg("assistant", "4."),
                                     user("And 3+3?")]})
    both("multi_turn_reasoning", {
        "messages": [user("hello"), msg("assistant", "Hello!", reasoning_content="r1"),
                     user("again"), msg("assistant", "Hi again", reasoning_content="r2"),
                     user("Explain radix cache.")]})
    both("multi_turn_reasoning_tools", {
        "messages": [user("hello"), msg("assistant", "Hello!", reasoning_content="r1"),
                     user("again"), msg("assistant", "Hi again"),
                     user("Explain radix cache.")], "tools": TOOLS})
    both("consecutive_users", {"messages": [user("a"), user("b"), msg("assistant", "c"),
                                            msg("assistant", "d"), user("e")]})
    both("empty_user", {"messages": [user("")]})
    both("empty_users_merge", {"messages": [user("a"), user(""), user("b")]})

    # System and developer messages hoisted into the leading system block.
    both("developer", {"messages": [msg("developer", "Answer in French."), user("Bonjour")]})
    both("developer_mid", {"messages": [user("Bonjour"), msg("assistant", "Salut!"),
                                        msg("developer", "Now answer in German."),
                                        user("Wie geht's?")]})
    both("developer_last", {"messages": [user("Bonjour"), msg("assistant", "Salut!"),
                                         msg("developer", "Now answer in German.")]})
    both("system_mid", {"messages": [user("a"), msg("assistant", "b"),
                                     msg("system", "Reminder: be nice."), user("c")]})
    both("multi_system", {"messages": [msg("system", "S1."), msg("system", "S2."),
                                       msg("developer", "D1."), user("Hi")]})
    both("empty_system", {"messages": [msg("system", ""), user("Hi")]})
    both("developer_empty", {"messages": [msg("developer", ""), user("Hi")]})
    add("mixed_case_roles", {"messages": [msg("SYSTEM", "s"), user("Hi"),
                                          msg("Assistant", "yo"), user("again")]})
    add("system_and_tools", {"messages": [msg("system", "You are a bot."), user("Hi"),
                                          msg("assistant", "Hey"),
                                          msg("system", "Reminder: be nice."),
                                          user("Weather?")], "tools": TOOLS})
    add("billing_header_system", {"messages": [
        msg("system", "x-anthropic-billing-header: abc\n  You are helpful."), user("Hi")]})

    # Multi-part content joined with blank lines.
    both("content_parts", {"messages": [
        msg("system", [{"type": "text", "text": "Sys A"}, {"type": "text", "text": "Sys B"}]),
        msg("user", [{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}])]})
    add("content_parts_tool_result", {"messages": [
        user("x"), msg("assistant", "", tool_calls=[call("ping", "{}", "c1")]),
        msg("tool", [{"type": "text", "text": "res 1"}, {"type": "text", "text": "res 2"}],
            tool_call_id="c1")], "tools": TOOLS})
    add("content_parts_assistant", {"messages": [
        user("x"), msg("assistant", [{"type": "text", "text": "A1"}, {"type": "text", "text": "A2"}]),
        user("y")]})
    add("content_parts_empty_list", {"messages": [msg("user", [])]})
    add("content_part_tool_reference", {"messages": [msg("user", [
        {"type": "text", "text": "Part 1"}, {"type": "tool_reference", "name": "x"}])]})
    add("content_part_thinking_assistant", {"messages": [
        user("x"), msg("assistant", [{"type": "thinking", "thinking": "hidden"},
                                     {"type": "text", "text": "Reply"}]), user("y")]})
    add("content_part_thinking_user", {"messages": [msg("user", [
        {"type": "thinking", "thinking": "x"}])]})
    add("content_part_image", {"messages": [msg("user", [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "http://x/y.png"}}])]})

    # latest_reminder placement.
    both("latest_reminder", {"messages": [user("Hi"), msg("latest_reminder", "Today is Monday.")]})
    add("latest_reminder_mid", {"messages": [user("Hi"), msg("latest_reminder", "R1."),
                                             msg("assistant", "Hello"), user("Bye")]})

    # Tool schemas and tool_choice.
    both("tools", {"messages": [user("Weather in Rome?")], "tools": TOOLS})
    both("tools_with_system", {"messages": [msg("system", "Sys."), user("Weather?")],
                               "tools": [WEATHER]})
    for choice_name, choice in (("none", "none"), ("auto", "auto"), ("required", "required"),
                                ("named", {"type": "function", "function": {"name": "ping"}})):
        both(f"tool_choice_{choice_name}", {"messages": [user("Hi")], "tools": TOOLS,
                                            "tool_choice": choice})
    add("tool_choice_named_missing", {"messages": [user("Hi")], "tools": TOOLS,
                                      "tool_choice": {"type": "function",
                                                      "function": {"name": "nope"}}})
    add("tools_empty_list", {"messages": [user("Hi")], "tools": []})
    add("tool_strict_nested", {"messages": [user("Hi")], "tools": [{"type": "function", "function": {
        "name": "plan", "strict": True, "description": "Plan",
        "parameters": {"type": "object", "title": "dropped", "properties": {
            "steps": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string", "description": "d", "minLength": 1},
                "n": {"type": "integer", "minimum": 0}}}},
            "mode": {"type": "string", "enum": ["a", "b"]},
            "ratio": {"type": "number", "maximum": 1.5}}}}}]})
    add("tool_strict_no_parameters", {"messages": [user("Hi")], "tools": [{"type": "function", "function": {
        "name": "noop", "strict": True}}]})
    add("tool_strict_bad_required", {"messages": [user("Hi")], "tools": [{"type": "function", "function": {
        "name": "bad", "strict": True, "parameters": {"type": "object", "properties": {
            "a": {"type": "string"}}, "required": ["b"]}}}]})
    add("tool_strict_additional_true", {"messages": [user("Hi")], "tools": [{"type": "function", "function": {
        "name": "bad", "strict": True, "parameters": {"type": "object", "properties": {
            "a": {"type": "string"}}, "additionalProperties": True}}}]})
    add("tool_extra_keys", {"messages": [user("Hi")], "tools": [{"type": "function", "defer_loading": True,
                                                                "function": {
        "name": "extra", "description": "", "defer_loading": True,
        "parameters": {"type": "object", "properties": {"q": {"type": "string", "x-extra": [1, 2.5, None, True]}},
                       "$defs": {"d": {"type": "string"}}}}}]})
    add("tool_parameters_not_object", {"messages": [user("Hi")], "tools": [{"type": "function", "function": {
        "name": "arr", "parameters": {"type": "array", "items": {"type": "string"}}}}]})
    add("tool_name_invalid", {"messages": [user("Hi")], "tools": [{"type": "function", "function": {
        "name": "bad.name", "parameters": {"type": "object"}}}]})
    strict_search = copy.deepcopy(SEARCH)
    strict_search["function"]["strict"] = True
    add("tool_strict_mixed", {"messages": [user("Hi")], "tools": [WEATHER, strict_search]})
    add("tool_strict_with_response_format", {"messages": [user("json")], "tools": [strict_search],
                                             "response_format": {"type": "json_object"}})
    add("tool_strict_flat", {"messages": [user("Hi")], "tools": [strict_search]})
    add("tool_names_duplicate", {"messages": [user("Hi")], "tools": [WEATHER, WEATHER]})
    add("tool_unicode_schema", {"messages": [user("Hi")], "tools": [{"type": "function", "function": {
        "name": "u", "description": "café \U0001f600 \"q\" \\ \n\t",
        "parameters": {"type": "object", "properties": {"n": {"type": "number", "default": 1e-7,
                                                              "maximum": 1e21, "minimum": -0.0},
                                                        "i": {"type": "integer", "default": 12345678901234567890}}}}}]})

    # Tool-call history and tool results.
    both("roundtrip", {"messages": copy.deepcopy(ROUNDTRIP), "tools": TOOLS})
    both("roundtrip_no_tools", {"messages": copy.deepcopy(ROUNDTRIP)})
    both("roundtrip_then_user", {"messages": copy.deepcopy(ROUNDTRIP) + [
        msg("assistant", "Sunny, 24 hits.", reasoning_content="done"), user("Thanks")],
        "tools": TOOLS})
    add("tool_result_reordered", {"messages": [user("Go"), msg("assistant", "", tool_calls=[
        call("ping", "{}", "c2"), call("ping", "{}", "c1")]),
        msg("tool", "second", tool_call_id="c2"), msg("tool", "first", tool_call_id="c1")],
        "tools": TOOLS})
    add("tool_result_out_of_call_order", {"messages": [user("Go"), msg("assistant", "", tool_calls=[
        call("ping", "{}", "c2"), call("ping", "{}", "c1"), call("ping", "{}", "c3")]),
        msg("tool", "first", tool_call_id="c1"), msg("tool", "third", tool_call_id="c3"),
        msg("tool", "second", tool_call_id="c2"), user("next")], "tools": TOOLS})
    add("tool_result_without_call_id", {"messages": [user("Ping."), msg("assistant", "", tool_calls=[
        call("ping", "{}", "c1")]), msg("tool", "pong")], "tools": TOOLS})
    add("tool_result_unknown_id", {"messages": [user("Ping."), msg("assistant", "", tool_calls=[
        call("ping", "{}", "c1")]), msg("tool", "pong", tool_call_id="zz")], "tools": TOOLS})
    add("tool_result_missing", {"messages": [user("Ping."), msg("assistant", "", tool_calls=[
        call("ping", "{}", "c1"), call("ping", "{}", "c2")]),
        msg("tool", "pong", tool_call_id="c1"), user("next")], "tools": TOOLS})
    add("tool_result_orphan", {"messages": [user("Ping."), msg("tool", "pong", tool_call_id="c1")],
                               "tools": TOOLS})
    add("tool_calls_empty_list", {"messages": [user("Ping."), msg("assistant", "", tool_calls=[]),
                                               user("x")], "tools": TOOLS})
    add("tool_call_null_content", {"messages": [user("Ping."), msg("assistant", None, tool_calls=[
        call("ping", "{}", "c1")]), msg("tool", None, tool_call_id="c1")], "tools": TOOLS})
    both("tool_call_arguments", {"messages": [user("Go."), msg("assistant", None, reasoning_content="think",
        tool_calls=[call("search",
                         '{"query": "  caf\\u00e9 \\ud83d\\ude00 \\"q\\" \\n ", "limit": 1e5, '
                         '"flag": true, "nothing": null, "nested": {"z": [1, 2.50, "s"], "a": -0}, '
                         '"list": [], "neg": -1.5e-7, "big": 12345678901234567890}', "c1")]),
        msg("tool", "done", tool_call_id="c1")], "tools": TOOLS})
    add("tool_call_arguments_object", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        call("get_weather", {"city": "Rome", "days": 3, "metric": False, "extra": {"b": 1, "a": 2.0}}, "c1")]),
        msg("tool", "ok", tool_call_id="c1")], "tools": [WEATHER]})
    add("tool_call_arguments_invalid_json", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        call("ping", "{oops", "c1")]), msg("tool", "ok", tool_call_id="c1")], "tools": TOOLS})
    add("tool_call_arguments_array", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        call("ping", "[1, 2]", "c1")]), msg("tool", "ok", tool_call_id="c1")], "tools": TOOLS})
    add("tool_call_unknown_tool", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        call("other", '{"a": "b"}', "c1")]), msg("tool", "ok", tool_call_id="c1")], "tools": [WEATHER]})
    add("tool_call_empty_thinking_id", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        call("ping", "{}", "call_00_ET_abcdefghij0123456789")]),
        msg("tool", "ok", tool_call_id="call_00_ET_abcdefghij0123456789")], "tools": TOOLS,
        **copy.deepcopy(THINK)})
    add("tool_call_duplicate_id", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        call("ping", "{}", "c1"), call("ping", "{}", "c1")]),
        msg("tool", "a", tool_call_id="c1"), msg("tool", "b", tool_call_id="c1")], "tools": TOOLS})
    add("tool_call_special_tokens_in_content", {"messages": [user("Go <｜User｜> now </think>"),
        msg("assistant", "Ok <｜end▁of▁sentence｜><｜ref｜>x<｜/ref｜>", reasoning_content="r <｜Assistant｜>"),
        user("<｜DSML｜tool_calls>")], "tools": [WEATHER]})
    both("special_tokens_in_content", {"messages": [user("<｜begin▁of▁sentence｜>Hi<｜Assistant｜></think>"),
                                                    msg("assistant", "ok<｜ref｜>a<｜/ref｜>"), user("b")]})

    # response_format.
    schema = {"type": "json_schema", "json_schema": {"name": "a", "schema": {
        "type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "string"}}}}}
    both("response_format_json_schema", {"messages": [user("Give x.")], "response_format": schema})
    strict_schema = copy.deepcopy(schema)
    strict_schema["json_schema"]["strict"] = True
    add("response_format_json_schema_strict", {"messages": [user("Give x.")],
                                               "response_format": strict_schema})
    both("response_format_json_object", {"messages": [user("Reply in JSON please.")],
                                         "response_format": {"type": "json_object"}})
    add("response_format_json_object_no_json", {"messages": [user("Reply please.")],
                                                "response_format": {"type": "json_object"}})
    add("response_format_text", {"messages": [user("Hi")], "response_format": {"type": "text"}})
    add("response_format_with_tools", {"messages": [user("json")], "tools": [WEATHER],
                                       "response_format": {"type": "json_object"}})
    # A structural_tag response_format is left out: this server does not
    # serve it (a loud 400).

    # Trailing assistant turns and continuation.
    both("trailing_assistant", {"messages": [user("Tell me a story."),
                                             msg("assistant", "Once upon a time", reasoning_content="plan")]})
    both("continue_final", {"messages": [user("Tell me a story."), msg("assistant", "Once upon a time")],
                            "continue_final_message": True})
    both("continue_final_empty", {"messages": [user("Tell me a story."), msg("assistant", "")],
                                  "continue_final_message": True})
    both("continue_final_reasoning", {"messages": [user("Tell me a story."),
                                                   msg("assistant", "", reasoning_content="Let me plan")],
                                      "continue_final_message": True})
    both("continue_final_reasoning_and_content", {"messages": [
        user("Tell me a story."), msg("assistant", "Once", reasoning_content="Let me plan")],
        "continue_final_message": True})
    add("continue_final_with_tools", {"messages": [user("Tell me."), msg("assistant", "Once")],
                                      "continue_final_message": True, "tools": [WEATHER]})
    add("continue_final_trailing_tool_calls", {"messages": [user("Ping."), msg("assistant", None, tool_calls=[
        call("ping", "{}", "c1")])], "continue_final_message": True})
    add("trailing_tool_calls", {"messages": [user("Ping."), msg("assistant", None, tool_calls=[
        call("ping", "{}", "c1")])]})
    add("prefix_field", {"messages": [user("Tell me."), msg("assistant", "Once", prefix=True)]})
    add("prefix_field_not_last", {"messages": [user("Tell me."), msg("assistant", "Once", prefix=True),
                                               user("more")]})

    # Quick-instruction tasks.
    for task in ("action", "query", "authority", "domain", "title", "read_url"):
        both(f"task_{task}", {"messages": [user("What is 2+2?")], "task": task})
    both("task_title_continue", {"messages": [user("hi"), msg("assistant", "Hel")],
                                 "task": "title", "continue_final_message": True})
    both("task_action_continue", {"messages": [user("hi"), msg("assistant", "Hel")],
                                  "task": "action", "continue_final_message": True})
    add("task_after_assistant", {"messages": [user("hi"), msg("assistant", "Hello")], "task": "query"})
    add("task_after_tool", {"messages": [user("Ping."), msg("assistant", "", tool_calls=[
        call("ping", "{}", "c1")]), msg("tool", "pong", tool_call_id="c1")], "task": "query",
        "tools": TOOLS})

    # Request knobs resolved next to the prompt.
    add("knob_max_tokens", {"messages": [user("Hi")], "max_tokens": 7})
    add("knob_skip_special_false", {"messages": [user("Hi")], "skip_special_tokens": False})
    add("knob_stop", {"messages": [user("Hi")], "stop": ["END", "\n\n"]})
    add("knob_separate_reasoning_false", {"messages": [user("Hi")], "separate_reasoning": False,
                                          **copy.deepcopy(THINK)})
    add("kwargs_effort_unknown_tier", {"messages": [user("Hi")],
                                       "chat_template_kwargs": {"thinking": True,
                                                                "reasoning_effort": "extreme"}})
    add("kwargs_effort_numeric_string", {"messages": [user("Hi")],
                                         "chat_template_kwargs": {"thinking": True,
                                                                  "reasoning_effort": "30"}})
    add("kwargs_effort_bool", {"messages": [user("Hi")],
                               "chat_template_kwargs": {"reasoning_effort": True}})
    add("kwargs_effort_none_string", {"messages": [user("Hi")],
                                      "chat_template_kwargs": {"thinking": True,
                                                               "reasoning_effort": "none"}})
    add("reasoning_object_float_effort", {"messages": [user("Hi")], "reasoning": {"effort": 0.5}})
    add("tool_call_without_type", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        {"id": "c1", "function": {"name": "ping", "arguments": "{}"}}]),
        msg("tool", "ok", tool_call_id="c1")], "tools": TOOLS})
    add("tool_call_without_arguments", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        {"id": "c1", "type": "function", "function": {"name": "ping"}}]),
        msg("tool", "ok", tool_call_id="c1")], "tools": TOOLS})
    add("tool_call_without_id", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        {"type": "function", "function": {"name": "ping", "arguments": "{}"}}]),
        msg("tool", "ok", tool_call_id="c1")], "tools": TOOLS})
    both("tool_results_then_user", {"messages": [user("Go."), msg("assistant", "", tool_calls=[
        call("ping", "{}", "c1"), call("get_weather", '{"city": "Oslo"}', "c2")]),
        msg("tool", "pong", tool_call_id="c1"), msg("tool", "cold", tool_call_id="c2"),
        user("Summarize."), user("Briefly.")], "tools": TOOLS})
    add("latest_reminder_list_content", {"messages": [user("Hi"), msg("latest_reminder", [
        {"type": "text", "text": "R"}])]})
    add("root_role", {"messages": [msg("root", "Be nice."), user("Hi")]})
    both("response_format_json_schema_tools", {"messages": [user("Give x.")], "tools": [WEATHER],
                                               "response_format": schema})
    # input_ids skip prompt encoding, so recipe never sees the messages.
    add("input_ids", {"messages": [user("Hi")], "input_ids": [1, 2, 3]})
    add("input_ids_unrenderable_messages", {"messages": [
        user("Ping."), msg("tool", "pong")], "input_ids": [5, 6],
        "reasoning_effort": "high"})
    add("error_empty_messages", {"messages": []})
    add("error_function_role", {"messages": [user("Hi"), msg("function", "x")]})
    add("error_user_no_content", {"messages": [{"role": "user"}]})
    add("error_assistant_no_content", {"messages": [user("Hi"), {"role": "assistant"}, user("x")]})
    return cases


def parse_cases():
    """(name, request, output_text, finish) for the output-parsing half: the text
    is encoded with the checkpoint tokenizer (special-token spellings become
    their ids), then ends as `finish` says."""
    think = copy.deepcopy(THINK)
    cases = []

    def add(name, request, text, finish="eos"):
        cases.append((name, request, text, finish))

    base = {"messages": [user("hi")]}
    tools = {"messages": [user("weather?")], "tools": TOOLS}
    calls = ('<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n'
             '<｜DSML｜parameter name="city" string="true">Paris "Nord"\n\\x</｜DSML｜parameter>\n'
             '<｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>\n'
             '</｜DSML｜invoke>\n<｜DSML｜invoke name="ping">\n</｜DSML｜invoke>\n'
             '</｜DSML｜tool_calls>')
    add("content", base, "Hello there! 😀 Ünïcode")
    add("content_leading_newlines", base, "\n\nHello")
    add("content_stray_think_end", base, "Hello</think> world")
    add("content_think_marker_text", base, "<think>not special</think>")
    add("reasoning", {**base, **think}, "Let me think.\n\n</think>\n\nHello")
    add("reasoning_leading_newline", {**base, **think}, "\nPlan</think>Answer")
    add("reasoning_unterminated", {**base, **think}, "still thinking", "length")
    add("reasoning_no_separate", {**base, **think, "separate_reasoning": False}, "Plan</think>Answer")
    add("reasoning_no_stream", {**base, **think, "stream_reasoning": False}, "Plan step</think>Answer")
    add("reasoning_unterminated_no_stream", {**base, **think, "stream_reasoning": False},
        "Plan step", "length")
    add("tool_calls", tools, "Sure.\n\n" + calls)
    add("tool_calls_thinking", {**tools, **think},
        "Need weather.\n\n</think>\n\n" + calls)
    add("tool_calls_in_reasoning", {**tools, **think}, "Need weather.\n\n" + calls)
    add("tool_calls_short_marker", tools,
        'Sure.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    add("tool_calls_unknown_tool", tools,
        '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="nope">\n'
        '<｜DSML｜parameter name="a" string="true">b</｜DSML｜parameter>\n'
        '</｜DSML｜invoke>\n</｜DSML｜tool_calls>')
    add("tool_calls_json_body", tools,
        '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n{"city": "Paris"}\n'
        '</｜DSML｜invoke>\n</｜DSML｜tool_calls>')
    add("tool_calls_length_cut", tools,
        '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n'
        '<｜DSML｜parameter name="city" string="true">Par', "length")
    add("tool_calls_after_text", tools, "Before\n\n" + calls + "\n\nafter text")
    add("tool_calls_tool_choice_none", {**tools, "tool_choice": "none"}, "Sure.\n\n" + calls)
    add("tool_calls_without_tools", base, "Sure.\n\n" + calls)
    add("tool_calls_required", {**tools, "tool_choice": "required"}, calls)
    add("tool_calls_task", {**tools, "task": "query"}, calls)
    add("task_title", {**base, **think, "task": "title"}, "A title")
    add("task_action", {**base, **think, "task": "action"}, "plan</think>act")
    add("continue_content", {"messages": [user("hi"), msg("assistant", "Hello")],
                             "continue_final_message": True, **think}, " world")
    add("continue_reasoning", {"messages": [user("hi"), msg("assistant", "", reasoning_content="Let")],
                               "continue_final_message": True, **think}, " me think</think>Done")
    add("continue_empty", {"messages": [user("hi"), msg("assistant", "")],
                           "continue_final_message": True, **think}, "\n\nPlan</think>Done")
    add("json_object", {"messages": [user("json please")], "response_format": {"type": "json_object"}},
        '```json\n{"a": 1}\n```')
    add("json_object_bare", {"messages": [user("json please")], "response_format": {"type": "json_object"}},
        'Here: {"a": [1]}')
    add("stop_string", {**base, "stop": ["END"]}, "Hello END", "stop_str:END")
    add("stop_string_split", {**base, "stop": ["<b>"]}, "a<b>", "stop_str:<b>")
    add("stop_string_keep", {**base, "stop": ["END"], "no_stop_trim": True}, "Hello END", "stop_str:END")
    add("stop_string_reasoning", {**base, **think, "stop": ["\n\n"]}, "Plan</think>Answer\n\n",
        "stop_str:\n\n")
    add("eos_no_trim", {**base, "no_stop_trim": True}, "Hello")
    add("abort", base, "Hel", "abort")
    add("unicode_split", base, "日本語のテキスト 🤭🤭")
    return cases


def corpus_prompt_cases(corpus):
    """The 47 single-turn prompts of the DeepSeek chat corpus (--chat-corpus) as user messages."""
    bos, user_token, assistant = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"
    cases = []
    for cell in corpus["cells"]:
        for index, prompt in enumerate(cell["prompts"]):
            text = prompt["text"]
            assert text.startswith(bos + user_token) and text.endswith(assistant + "</think>")
            content = text[len(bos + user_token):-len(assistant + "</think>")]
            cases.append((f"corpus_{cell['length']}x{cell['count']}_{index}", {},
                          {"messages": [user(content)]}))
    return cases
