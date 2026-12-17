"""CPU replay of the real chat-tokenization pipeline at the immutable pin."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", "")
    model = os.environ.get("QVAC_GRID_TEST_QWEN3_5_MODEL", "")
    if not root or not (Path(model) / "tokenizer.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: pinned upstream and checkpoint tokenizer required")
        return 0
    # Full imports exercise the production processor, rather than a callback
    # fixture. Refuse a moving checkout instead of silently testing its HEAD.
    assert subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip() == PIN
    sys.path.insert(0, str(Path(root) / "python"))
    try:
        from transformers import AutoTokenizer
        from sglang.srt.entrypoints.openai import serving_chat
        from sglang.srt.entrypoints.openai.serving_tokenize import OpenAIServingTokenize
        from sglang.srt.entrypoints.openai.protocol import TokenizeRequest
        from sglang.srt.parser.template_manager import TemplateManager
    except ImportError as error:
        print(f"QVAC_GRID_TEST_SKIPPED: upstream dependencies missing: {error}")
        return 0
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    hf_config = SimpleNamespace(**json.loads((Path(model) / "config.json").read_text()))
    # ModelConfig.vocab_size is hf_text_config.vocab_size; the chat request
    # validation bounds top_logprobs by it.
    text_config = getattr(hf_config, "text_config", None) or vars(hf_config)
    config = SimpleNamespace(hf_config=hf_config, context_len=8192, is_multimodal=False,
                             vocab_size=text_config["vocab_size"],
                             get_default_sampling_params=lambda: {})
    manager = SimpleNamespace(tokenizer=tokenizer, processor=None, model_config=config, model_path=model,
                              server_args=None, config_value=lambda _: None)
    template = TemplateManager()
    template.initialize_templates(manager, model)
    serving_chat.get_serving = lambda: SimpleNamespace(default_chat_template_kwargs={},
        trust_request_chat_template=False, allow_auto_truncate=False)
    serving_chat.get_model = lambda: SimpleNamespace(context_length=8192)
    serving = OpenAIServingTokenize(manager, template)
    cases = [dict(messages=[dict(role="user", content="Hello 世界")]),
             dict(messages=[]),
             dict(messages=[dict(role="system", content="Be brief."),
                            dict(role="user", content="Hello")]),
             dict(messages=[dict(role="SYSTEM", content="Hello"), dict(role="user", content="Hi")]),
             dict(messages=[dict(role="user", content=[dict(type="text", text="Hello")])])]
    for generation in [True, False, "true", "false", 1, 0]:
        cases.append(dict(messages=[dict(role="user", content="Hello")],
                          add_generation_prompt=generation))
    for thinking in [True, False]:
        cases.append(dict(messages=[dict(role="user", content="Hello")],
                          chat_template_kwargs=dict(enable_thinking=thinking)))
    tools = [dict(type="function", function=dict(name="weather", description="Weather",
             parameters=dict(type="object", properties=dict(city=dict(type="string")))))]
    for choice in ["auto", "none", "required", dict(type="function", function=dict(name="weather"))]:
        cases.append(dict(messages=[dict(role="user", content="Weather?")], tools=tools, tool_choice=choice))
    for continuation in [True, False, "true", "false"]:
        cases.append(dict(messages=[dict(role="user", content="Hello"),
                                   dict(role="assistant", content="Answer:")],
                          continue_final_message=continuation))
    for messages in [
            [dict(role="system", content="Only system")],
            [dict(role="system", content="First"), dict(role="system", content="Second"),
             dict(role="user", content="Hi")],
            [dict(role="user", content="Hi"), dict(role="system", content="Later")],
            [dict(role="developer", content="Developer"), dict(role="user", content="Hi")]]:
        cases.append(dict(messages=messages))
    for effort in ["low", "medium", "high"]:
        cases.append(dict(messages=[dict(role="user", content="Hi")], reasoning_effort=effort))
    for generation in [True, False]:
        cases.append(dict(messages=[dict(role="user", content="Hi"),
                                   dict(role="assistant", content="Answer:")],
                          continue_final_message=True, add_generation_prompt=generation))
    for special in [True, False, "true", "false"]:
        cases.append(dict(messages=[dict(role="user", content="Hi")],
                          add_generation_prompt=False, add_special_tokens=special))
    cases.append(dict(messages=[dict(role="user", content="Hi")],
                      chat_template_kwargs=dict(chat_template="untrusted")))
    expected = []
    for case in cases:
        request = TokenizeRequest.model_validate(case)
        response = asyncio.run(serving._handle_non_streaming_request(request, request, None))
        expected.append(response.model_dump() if hasattr(response, "model_dump")
                        else json.loads(response.body))
    output = subprocess.check_output([sys.argv[1], model],
        input="".join(json.dumps(case) + "\n" for case in cases), text=True)
    actual = [json.loads(line) for line in output.splitlines()]
    assert len(actual) == len(expected), output
    failures = [(case, native, upstream) for case, native, upstream in zip(cases, actual, expected)
                if native != upstream]
    assert not failures, json.dumps(failures, ensure_ascii=False)
    print(json.dumps(dict(upstream=PIN, chat_cases=len(cases))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
