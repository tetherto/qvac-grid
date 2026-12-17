"""SGLang's unchanged mask resolver with a real HF/Rust tokenizer, versus native."""
import ast
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from typing import Optional

SHA = "287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10"
REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.call([python, __file__, *sys.argv[1:]])
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        print("QVAC_GRID_TEST_SKIPPED: upstream source required")
        return 77
    try:
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders, Regex
        from transformers import PreTrainedTokenizerFast
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: target transformers/tokenizers required")
        return 77
    path = Path(source) / "python/sglang/srt/speculative/dflash_worker_v2.py"
    if not path.exists():
        print("QVAC_GRID_TEST_SKIPPED: target worker source missing")
        return 77
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_resolve_mask_token_id")
    scope = dict(Optional=Optional, get_parallel=lambda: NS(tp_rank=0), logger=logging.getLogger(__name__))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    resolve = scope[method.name]
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab.update({"abc": len(vocab), "<existing>": len(vocab) + 1, "<unk>": len(vocab) + 2})
    cases = []
    with tempfile.TemporaryDirectory(prefix="dflash-tokenizer-") as scratch:
        for variant in range(6):
            directory = Path(scratch) / str(variant)
            directory.mkdir()
            backend = Tokenizer(models.BPE(vocab, []))
            backend.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(Regex(REGEX), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
            backend.decoder = decoders.ByteLevel()
            if variant in (4, 5): backend.add_special_tokens(["<existing>"])
            kwargs = dict(unk_token="<unk>")
            if variant == 1: kwargs["mask_token"] = "<existing>"
            if variant in (2, 4, 5): kwargs["mask_token"] = "<registered>"
            if variant == 3: kwargs["mask_token"] = "<m'ask>"
            tok = PreTrainedTokenizerFast(tokenizer_object=backend, **kwargs)
            tok.save_pretrained(directory)
            if variant in (4, 5):
                (directory / "special_tokens_map.json").write_text(json.dumps(dict(mask_token="<existing>")))
                config_file = directory / "tokenizer_config.json"
                config = json.loads(config_file.read_text())
                if variant == 4: config["added_tokens_decoder"] = {}
                else: config.pop("added_tokens_decoder", None)
                config_file.write_text(json.dumps(config))
            for mask, override, limit in itertools.product(
                    ["", "a", "abc", "<existing>", "<registered>", "<new>", "<m'ask>", "<both'\"quotes>", "<新>", "<line\n>"],
                    [None, -1, 0, 256, 257, 259, 260], [1, 259, 261, 1024]):
                cases.append(dict(directory=str(directory), mask=mask, override=override,
                                  vocab=limit, text=f"abc{mask}abc"))
            for name in ["abc", "<existing>", "<unk>", "<registered>", "<new>", "<new>long", "<新>"]:
                cases.append(dict(directory=str(directory), mask=name, override=None,
                                  vocab=1024, text=f"abc{name}abc", register=name))
        for mask, override, limit in itertools.product(["", "<new>"], [None, -1, 0, 32], [1, 64]):
            cases.append(dict(directory=None, mask=mask, override=override, vocab=limit, text=""))
        expected = []
        for c in cases:
            tokenizer = PreTrainedTokenizerFast.from_pretrained(c["directory"]) if c["directory"] else None
            if "register" in c: tokenizer.add_special_tokens(dict(mask_token=c["register"]))
            worker = NS(target_worker=NS(tokenizer=tokenizer, model_runner=NS(model_config=NS(vocab_size=c["vocab"]))))
            result = {}
            try: result["id"] = resolve(worker, mask_token=c["mask"], mask_token_id=c["override"])
            except (ValueError, RuntimeError) as error: result.update(error=str(error), type=type(error).__name__)
            if tokenizer:
                ids = tokenizer.encode(c["text"], add_special_tokens=False)
                result.update(size=len(tokenizer), mask=tokenizer.mask_token, encoded=ids,
                              plain=tokenizer.encode("abc", add_special_tokens=False),
                              decoded=tokenizer.decode(ids, clean_up_tokenization_spaces=False),
                              skip=tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                              backend=json.loads(tokenizer.backend_tokenizer.to_str()))
                # encode_plain ignores added tokens, including a promoted BPE token.
                result["plain"] = [vocab[ch] for ch in "abc"]
            expected.append(result)
        replay = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                                text=True, capture_output=True, check=True)
        actual = [json.loads(line) for line in replay.stdout.splitlines()]
        assert len(actual) == len(expected), replay.stderr
        for i, (got, want) in enumerate(zip(actual, expected)):
            # Native words an error's closing remark in its own terms; the
            # sentences that state the failure must match exactly.
            for result in (got, want):
                if "error" in result: result["error"] = result["error"].rsplit(". ", 1)[0]
            if got != want:
                diff = {key: (got.get(key), want.get(key)) for key in got.keys() | want.keys()
                        if got.get(key) != want.get(key)}
                if "backend" in diff:
                    diff["backend"] = (got["backend"]["added_tokens"], want["backend"]["added_tokens"])
                raise AssertionError((i, cases[i], diff))
    print(f"{len(cases)} exact T mask-resolution/tokenizer-state cases passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
