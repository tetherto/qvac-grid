"""Native BPE encoding versus HF tokenizers (models/bpe/word.rs merge_all).

Trained and hand-written byte-level BPE tokenizers always run. Checkpoint
tokenizers (QVAC_GRID_TEST_TOKENIZER_REGRESSION_MODELS, colon-separated) add
multilingual text, long single pieces and, with
QVAC_GRID_TEST_TOKENIZER_PROMPTS (a JSON list of strings), recorded prompts.
Every text must give identical ids, and native encoding must stay within a
small factor of HF's time (the previous rescan per merge was quadratic in
the piece length).
"""
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

QWEN3_5_REGEX = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
                 r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
GROUPED_DIGIT_REGEX = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
                       r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

MULTILINGUAL = [
    "The quick brown fox jumps over the lazy dog. It's 2026; we'll see 1,234,567 tokens.",
    "Hello, world!\n\n  Indented line\twith tab\r\nWindows newline   trailing   ",
    "敏捷的棕色狐狸跳过了懒狗。今天天气很好，我们去公园散步吧！",
    "日本語のテキストとカタカナ、ひらがな、漢字が混ざっています。",
    "한국어 문장도 포함합니다. 안녕하세요, 세계!",
    "Съешь же ещё этих мягких французских булок, да выпей чаю.",
    "مرحبا بالعالم، هذا نص عربي للاختبار.",
    "यह हिंदी में एक परीक्षण वाक्य है।",
    "ภาษาไทยไม่มีการเว้นวรรคระหว่างคำซึ่งทำให้เป็นชิ้นยาว",
    "Tiếng Việt có dấu: Xin chào thế giới, đây là một câu thử nghiệm.",
    "Combining marks: é ä ô ñ (NFD) versus é ä ô ñ (NFC).",
    "Emoji 😀🚀👩‍💻🏳️‍🌈 and symbols ∑∫√∞ ≠ ≤ ≥ → ⇒ ©®™",
    "Code: def f(x):\n    return {'a': [1, 2, 3], \"b\": x ** 2}  # comment\n",
    "Numbers 3.14159 0xDEADBEEF 1e-9 -42 +7 1_000_000 ２０２６ ٣٤٥",
    "Mixed中文English日本語한국어Русский",
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n4<|im_end|>",
    "Repeated aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa and abababababababababab",
    "don't won't shouldn't I'm you're they've we'd she'll DON'T",
    "",
    " ",
    "\n",
]


def long_pieces(rng):
    letters = "abcdefghijklmnopqrstuvwxyz"
    return [
        "".join(rng.choice(letters) for _ in range(80_000)),
        "".join(chr(rng.randrange(0x4E00, 0x9FA5)) for _ in range(50_000)),
        "a" * 20_000,
        "ab" * 10_000,
        "".join(rng.choice("ab") for _ in range(30_000)),
        "".join(chr(rng.randrange(0x0400, 0x0450)) for _ in range(30_000)),
    ]


def trained(directory, regex, corpus, vocab_size, tokenizers):
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False, special_tokens=["<|im_start|>", "<|im_end|>"]))
    directory.mkdir()
    backend.save(str(directory / "tokenizer.json"))
    return directory


def handwritten(directory):
    """Merges out of training order and a repeated pair (the last rank wins)."""
    from tokenizers import pre_tokenizers
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    merges = [("ab", "c"), ("a", "b"), ("b", "c"), ("a", "a"), ("aa", "aa"), ("aa", "a"),
              ("b", "a"), ("ba", "b"), ("c", "c"), ("a", "bc"), ("b", "c")]
    for left, right in merges:
        for token in (left, right, left + right):
            vocab.setdefault(token, len(vocab))
    root = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN3_5_REGEX}, "behavior": "Isolated",
             "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
             "use_regex": False}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                    "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": [f"{left} {right}" for left, right in merges]},
    }
    directory.mkdir()
    (directory / "tokenizer.json").write_text(json.dumps(root, ensure_ascii=False))
    return directory


def random_vocabulary_text(tokenizer, rng, count):
    """vLLM's random dataset: decoded runs of vocabulary IDs."""
    size = tokenizer.get_vocab_size(with_added_tokens=False)
    return tokenizer.decode([rng.randrange(0, size) for _ in range(count)])


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.call([str(Path(venv, "bin/python")), __file__, *sys.argv[1:]])
    try:
        import tokenizers
        from tokenizers import Tokenizer
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: tokenizers required")
        return 77
    probe = sys.argv[1]
    rng = random.Random(20261204)
    cases = []  # (directory, label, text)
    with tempfile.TemporaryDirectory(prefix="tokenizer-bpe-") as scratch:
        scratch = Path(scratch)
        corpus = MULTILINGUAL * 20 + [
            " ".join("".join(rng.choice("abcdefghij") for _ in range(rng.randrange(1, 12)))
                     for _ in range(200)) for _ in range(50)]
        synthetic = [
            trained(scratch / "qwen3_5", QWEN3_5_REGEX, corpus, 3000, tokenizers),
            trained(scratch / "grouped", GROUPED_DIGIT_REGEX, corpus, 2000, tokenizers),
            handwritten(scratch / "handwritten"),
        ]
        small = MULTILINGUAL + [
            "".join(rng.choice("abc ") for _ in range(rng.randrange(1, 400))) for _ in range(200)]
        for directory in synthetic:
            for index, text in enumerate(small + long_pieces(rng)):
                cases.append((directory, f"{directory.name}#{index}", text))
        models = [Path(p) for p in os.environ.get(
            "QVAC_GRID_TEST_TOKENIZER_REGRESSION_MODELS", "").split(":") if p]
        prompts_file = os.environ.get("QVAC_GRID_TEST_TOKENIZER_PROMPTS")
        prompts = json.loads(Path(prompts_file).read_text()) if prompts_file else []
        for directory in models:
            if not (directory / "tokenizer.json").is_file():
                print(f"QVAC_GRID_TEST_SKIPPED: {directory}/tokenizer.json missing")
                return 77
            reference = Tokenizer.from_file(str(directory / "tokenizer.json"))
            texts = MULTILINGUAL + long_pieces(rng) + [
                random_vocabulary_text(reference, rng, n) for n in (64, 4096, 32768)]
            for index, text in enumerate(texts):
                cases.append((directory, f"{directory.name}#{index}", text))
            for index, text in enumerate(prompts):
                cases.append((directory, f"{directory.name}/prompt{index}", text))

        requests = "".join(json.dumps({"directory": str(d), "text": t}) + "\n"
                           for d, _, t in cases)
        completed = subprocess.run([probe], input=requests, capture_output=True, text=True,
                                   timeout=3000)
        if completed.returncode != 0:
            print(completed.stderr)
            return 1
        answers = [json.loads(line) for line in completed.stdout.splitlines()]
        assert len(answers) == len(cases), (len(answers), len(cases))
        references = {}
        failures = 0
        slowest = (0.0, "")
        for (directory, label, text), answer in zip(cases, answers):
            reference = references.setdefault(
                directory, Tokenizer.from_file(str(directory / "tokenizer.json")))
            start = time.perf_counter()
            expected = reference.encode(text, add_special_tokens=False).ids
            hf_seconds = time.perf_counter() - start
            if "error" in answer:
                print(f"{label}: native error {answer['error']}")
                failures += 1
                continue
            if answer["ids"] != expected:
                first = next((i for i, (a, b) in enumerate(zip(answer["ids"], expected)) if a != b),
                             min(len(answer["ids"]), len(expected)))
                print(f"{label}: ids differ at {first} (native {len(answer['ids'])}, "
                      f"HF {len(expected)} tokens)")
                failures += 1
            seconds = answer["seconds"]
            slowest = max(slowest, (seconds, label))
            if seconds > max(1.0, 20 * hf_seconds):
                print(f"{label}: native {seconds:.2f} s vs HF {hf_seconds:.2f} s "
                      f"({len(text)} characters)")
                failures += 1
            if label.split("#")[0] in {m.name for m in models} or "/prompt" in label:
                print(f"{label}: {len(text)} chars, {len(expected)} tokens, native "
                      f"{seconds:.3f} s, HF {hf_seconds:.3f} s")
        print(f"{len(cases)} texts, {failures} failures, slowest native {slowest[0]:.3f} s "
              f"({slowest[1]}), tokenizers {tokenizers.__version__}")
        return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
