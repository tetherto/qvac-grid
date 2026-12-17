#!/usr/bin/env python3
"""Write the DeepSeek V4 chat-API golden file from SGLang (no GPU).

Every case of deepseek_chat_recipe_corpus.py goes through the real
OpenAIServingChat with deepseek-recipe 0.2.0: prompt rendering through
_convert_to_internal_request, output parsing through the encoding adapter's
parse_chat_response and stream_chat_chunks. Two servers are recorded: the
served flags (no --reasoning-parser / --tool-call-parser) and both DeepSeek V4
parsers. The native CTest qvac_grid_deepseek_chat_recipe_parity compares
against the file byte for byte.

Usage (reference venv): python deepseek_chat_recipe_golden.py --model CHECKPOINT
    --chat-corpus p4-deepseek-chat-corpus.json --output GOLDEN.json
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepseek_chat_recipe_corpus as corpus  # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

UPSTREAM = SGLANG_COMMIT
# Prompts longer than this are recorded as a digest of their ids and text.
FULL_IDS_LIMIT = 2048
SERVERS = {"default": {}, "parsers": {"reasoning_parser": "deepseek-v4",
                                       "tool_call_parser": "deepseekv4"}}
ENV_KEYS = ("SGLANG_DEFAULT_THINKING", "SGLANG_DSV4_REASONING_EFFORT", "SGLANG_TOOL_STRICT_LEVEL")


def ids_digest(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


class Upstream:
    def __init__(self, model, spec="dsv4"):
        self.spec = spec
        from transformers import AutoTokenizer

        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.parser import deepseek_recipe_renderer

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        # The ModelConfig a reference server builds for this checkpoint with
        # --context-length 131072 (the native test's context length): it decides
        # is_multimodal (V4.1's vision tower accepts image parts), hf_config and
        # the vocab_size that bounds top_logprobs.
        self.model_config = ModelConfig(model, context_length=131072)
        self.renders = []
        original = deepseek_recipe_renderer.DeepSeekRecipe.encode
        renders = self.renders

        def encode(recipe, body, **kwargs):
            # The rendered prompt text of the same conversation (before the
            # server's task and budget id splices), for the native text check.
            recipe_module = deepseek_recipe_renderer.load_deepseek_recipe()
            normalized = deepseek_recipe_renderer.pre_normalize(body)
            normalized["model"] = recipe.model
            if kwargs.get("effort_budget") is not None:
                normalized["reasoning_effort"] = deepseek_recipe_renderer.BUDGET_TIER
            try:
                converted = recipe_module.ChatCompletionRequest(normalized).convert(recipe._options)
                renders.append(recipe._encoding.render_conversation(converted.conversation).prompt)
            except Exception:  # noqa: BLE001 - the real call reports it
                renders.append(None)
            return original(recipe, body, **kwargs)

        deepseek_recipe_renderer.DeepSeekRecipe.encode = encode
        self._servings = {}

    def serving(self, server, env):
        key = (server, tuple(sorted(env.items())))
        if key in self._servings:
            return self._servings[key]
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        for name in ENV_KEYS:
            os.environ.pop(name, None)
        os.environ.update(env)
        reset_context()
        args = ServerArgs(model_path="dummy", **SERVERS[server])
        publish(args, role="tokenizer")
        manager = SimpleNamespace(
            model_path="dummy", served_model_name="dummy", server_args=args,
            tokenizer=self.tokenizer,
            model_config=self.model_config,
            config_value=lambda name: getattr(args, name))
        template_manager = SimpleNamespace(
            chat_template_name=None, jinja_template_content_format=None,
            reasoning_config=None, force_reasoning=False, python_chat_template=None,
            jinja_template_may_reorder_tool_results=False)
        chat = OpenAIServingChat(manager, template_manager)
        self._servings[key] = (chat, args)
        return chat, args

    def activate(self, server, env):
        from sglang.srt.runtime_context import publish, reset_context

        chat, args = self.serving(server, env)
        for name in ENV_KEYS:
            os.environ.pop(name, None)
        os.environ.update(env)
        reset_context()
        publish(args, role="tokenizer")
        return chat

    def render(self, server, env, payload):
        from pydantic import ValidationError

        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        chat = self.activate(server, env)
        try:
            request = ChatCompletionRequest.model_validate(copy.deepcopy(payload))
        except ValidationError as error:
            return {"error": "validation", "message": str(error).splitlines()[0]}
        error = chat._validate_request(request)
        if error:
            return {"error": "request", "message": error}
        del self.renders[:]
        try:
            adapted, _ = chat._convert_to_internal_request(request)
        except ValueError as error:
            return {"error": "request", "message": str(error)}
        ids = list(adapted.input_ids)
        params = adapted.sampling_params
        result = {"require_reasoning": bool(adapted.require_reasoning),
                  "skip_special_tokens": params.get("skip_special_tokens", True)}
        constraint = params.get("structural_tag")
        if constraint is not None:
            result["constraint"] = json.loads(constraint) if isinstance(constraint, str) else constraint
        text = self.renders[-1] if self.renders else None
        if len(ids) > FULL_IDS_LIMIT:
            result["input_ids_sha256"] = ids_digest(ids)
            result["input_ids_len"] = len(ids)
            result["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        else:
            result["input_ids"] = ids
            result["text"] = text
        return result

    def output_ids(self, text, finish):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        eos = self.tokenizer.convert_tokens_to_ids("<｜end▁of▁sentence｜>")
        if finish == "eos":
            return ids + [eos], {"type": "stop", "matched": eos}
        if finish == "length":
            return ids, {"type": "length", "length": len(ids)}
        if finish == "abort":
            return ids, {"type": "abort", "message": "aborted"}
        assert finish.startswith("stop_str:")
        return ids, {"type": "stop", "matched": finish[len("stop_str:"):]}

    def parse(self, payload, text, finish):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        chat = self.activate("parsers", {})
        output_ids, finish_reason = self.output_ids(text, finish)
        request = ChatCompletionRequest.model_validate(copy.deepcopy(payload))
        # _convert_to_internal_request moves chat_template_kwargs.reasoning_effort;
        # a request it rejects never reaches output parsing.
        chat._convert_to_internal_request(request)
        output = chat._encoding_output()
        reasoning, content, tool_calls, final_reason = output.parse_chat_response(
            request=request, output_ids=list(output_ids), finish_reason=dict(finish_reason))
        result = {
            "reasoning": reasoning, "content": content,
            "tool_calls": None if tool_calls is None else [
                {"index": call.index, "name": call.function.name,
                 "arguments": call.function.arguments} for call in tool_calls],
            "finish_type": final_reason["type"],
            "finish_matched": final_reason.get("matched"),
        }
        parsers, has_tool_calls, steps = {}, {}, []
        for end in range(1, len(output_ids) + 1):
            last = end == len(output_ids)
            pieces = []
            for chunk in output.stream_chat_chunks(
                    content={"output_ids": output_ids[:end],
                             "meta_info": {"id": "chat", "completion_tokens": end,
                                           "finish_reason": finish_reason if last else None}},
                    index=0, request=request, created=0, parser_dict=parsers,
                    has_tool_calls=has_tool_calls, choice_logprobs=None,
                    finish_reason_type=finish_reason["type"] if last else None, usage=None):
                delta = json.loads(chunk.removeprefix("data: "))["choices"][0]["delta"]
                if delta.get("reasoning_content"):
                    pieces.append({"reasoning": delta["reasoning_content"]})
                if delta.get("content"):
                    pieces.append({"content": delta["content"]})
                for call in delta.get("tool_calls") or []:
                    pieces.append({"tool_call": {"index": call["index"],
                                                 "name": call["function"]["name"],
                                                 "arguments": call["function"]["arguments"]}})
            steps.append(pieces)
        result["stream"] = steps
        result["stream_has_tool_calls"] = bool(has_tool_calls.get(0))
        return {"output_ids": output_ids, "finish_reason": finish_reason, "result": result}


def text_detector_cases(spec):
    """The registered DSML detector's complete/incomplete/streamed contract."""
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    parser_name = "deepseekv41" if spec == "dsv41" else "deepseekv4"
    inputs = [(name, payload, text) for name, payload, text, _ in corpus.parse_cases()]
    base = {"messages": [corpus.user("hello")], "tools": corpus.TOOLS}
    for name, text in [
        ("bare_self_close", '<｜DSML｜invoke name="ping"/>'),
        ("bare_invoke", 'prefix\n\n<｜DSML｜invoke name="ping"></｜DSML｜invoke>'),
        ("malformed_parameter", '<｜DSML｜invoke name="ping"><｜DSML｜parameter name="x">bad</｜DSML｜parameter></｜DSML｜invoke>'),
        ("invalid_json", '<｜DSML｜invoke name="ping">{"x":NaN}</｜DSML｜invoke>'),
        ("bad_then_valid", '<｜DSML｜invoke name="ping">bad</｜DSML｜invoke><｜DSML｜invoke name="ping"/>'),
        ("trailing_whitespace", "hello \n\t"),
        ("partial_marker", "hello\n\n<｜DSML｜inv"),
        ("unclosed_invoke", '<｜DSML｜invoke name="ping">{"x":2}'),
    ]:
        inputs.append((name, base, text))
    cases = []
    for name, payload, text in inputs:
        if spec == "dsv41":
            text = text.replace("｜tool_calls", "｜ calls").replace("｜invoke", "｜ invoke").replace("｜parameter", "｜ parameter")
        tools = [Tool.model_validate(tool) for tool in payload.get("tools", [])]
        parser = FunctionCallParser(tools, parser_name)
        content, calls = parser.parse_non_stream(text)
        item = {"name": name, "request": payload, "text": text,
                "nonstream": {"content": content, "calls": [
                    {"name": call.name, "arguments": call.parameters} for call in calls]}, "streams": []}
        for width in (1, 7, 4096):
            chunks = [text[at:at + width] for at in range(0, len(text), width)]
            parser = FunctionCallParser(tools, parser_name)
            steps = []
            for chunk in chunks:
                content, calls = parser.parse_stream_chunk(chunk)
                steps.append({"content": content, "calls": [
                    {"index": call.tool_index, "name": call.name, "arguments": call.parameters} for call in calls]})
            content, calls = parser.parse_stream_end()
            steps.append({"content": content, "calls": [
                {"index": call.tool_index, "name": call.name, "arguments": call.parameters} for call in calls]})
            item["streams"].append({"chunks": chunks, "steps": steps})
        cases.append(item)
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--spec", choices=("dsv4", "dsv41"), default="dsv4")
    parser.add_argument("--chat-corpus",
                        help="the U0 47-prompt DeepSeek chat corpus (p4-deepseek-chat-corpus.json)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.spec == "dsv41":
        SERVERS["parsers"] = {"reasoning_parser": "deepseek-v41", "tool_call_parser": "deepseekv41"}
        SERVERS["reasoning_only"] = {"reasoning_parser": "deepseek-v41"}
        SERVERS["tools_only"] = {"tool_call_parser": "deepseekv41"}
        global ENV_KEYS
        ENV_KEYS = ("SGLANG_DEFAULT_THINKING", "SGLANG_DSV41_REASONING_EFFORT", "SGLANG_TOOL_STRICT_LEVEL")
    upstream = Upstream(args.model, args.spec)
    chat_corpus = json.loads(Path(args.chat_corpus).read_text()) if args.chat_corpus else {"cells": []}
    render = []
    cases = corpus.render_cases() + corpus.corpus_prompt_cases(chat_corpus)
    if args.spec == "dsv41":
        for budget in (-1, 0, 1, 25, 100, 101, 0.0, 0.005, 0.015, 0.025, 0.99, 1.0, -0.1):
            cases.append((f"v41_budget_{budget}", {}, {"messages": [corpus.user("budget")],
                          "chat_template_kwargs": {"thinking": True, "reasoning_effort": budget}}))
        for budget in ("1", "100", "0.25"):
            cases.append((f"v41_env_budget_{budget}", {"SGLANG_DSV41_REASONING_EFFORT": budget},
                          {"messages": [corpus.user("budget")], **corpus.THINK}))
        for level in (0, 1, 2):
            for choice in ("auto", "required", {"type": "function", "function": {"name": "get_weather"}}):
                for strict in (False, True):
                    tools = copy.deepcopy(corpus.TOOLS[:1])
                    tools[0]["function"]["strict"] = strict
                    cases.append((f"v41_constraint_{level}_{choice}_{strict}", {"SGLANG_TOOL_STRICT_LEVEL": str(level)},
                                  {"messages": [corpus.user("weather")], "tools": tools, "tool_choice": choice}))
        for parallel in (False, True):
            cases.append((f"v41_parallel_{parallel}", {}, {"messages": [corpus.user("weather")],
                          "tools": copy.deepcopy(corpus.TOOLS), "tool_choice": "required",
                          "parallel_tool_calls": parallel}))
    for name, env, payload in cases:
        if args.spec == "dsv41":
            env = {key.replace("DSV4_", "DSV41_"): value for key, value in env.items()}
        render.append({"name": name, "env": env, "request": payload,
                       "servers": {server: upstream.render(server, env, payload)
                                   for server in SERVERS}})
    parse = []
    for name, payload, text, finish in corpus.parse_cases():
        if args.spec == "dsv41":
            text = text.replace("｜tool_calls", "｜ calls").replace("｜invoke", "｜ invoke").replace("｜parameter", "｜ parameter")
        parse.append({"name": name, "request": payload, **upstream.parse(payload, text, finish)})
    tokenizer_file = Path(args.model) / "tokenizer.json"
    golden = {
        "upstream": UPSTREAM,
        "architecture": "DeepseekV41ForCausalLM" if args.spec == "dsv41" else "DeepseekV4ForCausalLM",
        "deepseek_recipe": importlib.metadata.version("deepseek-recipe"),
        "tokenizer_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),
        "servers": SERVERS,
        "render": render,
        "parse": parse,
        "text_detector": text_detector_cases(args.spec),
    }
    # One case per line keeps the file diffable.
    lines = []
    for key, value in golden.items():
        if isinstance(value, list):
            cases = ",\n".join(json.dumps(case, ensure_ascii=False, separators=(",", ":"))
                               for case in value)
            lines.append(f"{json.dumps(key)}: [\n{cases}\n]")
        else:
            lines.append(f"{json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}")
    Path(args.output).write_text("{\n" + ",\n".join(lines) + "\n}\n")
    errors = sum(1 for case in render for result in case["servers"].values() if "error" in result)
    print(json.dumps({"render": len(render), "parse": len(parse), "render_errors": errors}))


if __name__ == "__main__":
    main()
