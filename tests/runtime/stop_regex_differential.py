"""SGLang's stop_regex admission, SamplingParams regex bounds, Python re.search
and Req speculative finish vs native."""
import ast
import json
import os
import re
import random
import subprocess
import sys
from pathlib import Path
import hashlib
from typing import Optional, Union
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 77
    try:
        cost = subprocess.check_output(["git", "-C", source, "show",
            f"{PIN}:python/sglang/srt/sampling/stop_regex.py"])
        raw = subprocess.check_output(["git", "-C", source, "show",
            f"{PIN}:python/sglang/srt/sampling/sampling_params.py"])
    except subprocess.CalledProcessError:
        print("QVAC_GRID_TEST_SKIPPED: pinned upstream source unavailable")
        return 77
    # The reference admission walk (validate_stop_regex) runs unchanged.
    admission = {}
    exec(compile(cost, "pinned-stop-regex", "exec"), admission)
    admission_cases = check_admission(admission)
    # Use the exact reference parser walk without importing CUDA-dependent
    # modules.
    import sre_parse
    scope = dict(sre_parse=sre_parse, MAX_LEN=2**30,
                 logger=type("Logger", (), {"warning": lambda *args: None})())
    nodes = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef)
             and node.name in ("get_max_seq_length", "_max_length_from_subpattern")]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "pinned-regex", "exec"), scope)
    patterns = ["", "a", "abc", "[ab]", "[^a-z]", "[^a]", "[^é]", r"[^\n]", r"[^\u0041]", ".", "^a$", r"\Aa\Z",
        "a|bc", "a(b|cd)e", "a?b", "a*b", "a+b", "a{2,4}b", "a{2}b", "a{,3}",
        "a{3,}", "a{3,5}?", r"\d{2,4}", r"\w+", r"\s", r"\babc\b", r"\B",
        "(?:ab){2}", "(?i:abc)", "(?i)abc", "(?m)^a$", "(?s)a.b", "(?x)a # x\n b",
        "(?x:a b)c", "(?#comment)ab", "(?=ab)ab", "(?!bc)a", "(?<=a)b", "(?<!a)b",
        r"(?P<x>ab)(?P=x)", r"(ab)\1", r"\101", r"\x41", r"\u0041", r"\U0001f642",
        r"[\u0041]", r"[\]]", r"[\v]", r"\v", "é{2,3}", "猫|🙂", "[é猫]",
        "(?>ab)", "a++", "a{2,3}+", "[", "(", "*", "a" * 257,
        r"\s", r"\S", r"[\s]", r"[^\s]", r"\w", r"\W", r"\d", r"\D",
        "(?i)i", "(?i)k", "(?i)s", "(?i)[a-z]", "(?u)abc",
        "(?|a)", "(?<x>a)", "a\\g{1}", "a\\p{L}", "(?i:i)(?-i:i)",
        r"(?i)\x69", r"(?i)\u0130", r"(?i)[^\u0130]", "(?i)[I-J]",
        "(?u:abc)", "(?ui:abc)", r"\x4", r"\x{41}", r"\777",
        r"[\w]", r"[^\w]", r"[\W]", r"[^\W]", r"[a\W_]", r"[^a\W_]",
        r"[\w\W]", r"[^\w\W]", r"[\b\w]", r"[\]\W]", r"[]\W]",
        r"[-\W]", r"[\W-]", r"[a\-\W]", r"[a-\W]", r"[\W-a]",
        r"[a-\w]", r"[\w-a]", r"\b", r"\b\w+\b", r"\B\W+\B",
        r"(?i:\w\b)\W", r"(?<=\w)\W", r"(?<=[^\W])\W",
        r"(?#\w\W\b\B)\w"]
    texts = ["", "a", "abc", "abab", "a\nb", "A", "ABC", "éé", "猫🙂", "🙂",
             "123", " 12 ", "\n", "\v", "ab\n", "aab", "!!",
             "\x1c", "\x1f", "\u0085", "\u00a0", "\u2003", "\u2028",
             "İ", "ı", "ſ", "K", "Ⅷ", "²", "\u0301", "_", "١",
             "\u203f", "\u2040", "\u2054", "\ufe33", "\uff3f", "\u20dd", "\u0903",
             "a\u0301", "\u0301a", "a\u0301b", "a\u203fb", "_\u0301", "\u0301_",
             "\u0301\u203f", "]\u0301", "-\u0301", "\b"]
    cases = [dict(pattern=p, text=t) for p in patterns for t in texts]
    raw_cases = [[0xe4], [0xe4, 0xbd], [0xe4, 0xbd, 0xa0], [0xff, 0xff],
                 [0xc0, 0x80], [0xed, 0xa0, 0x80], [0xf0, 0x9f], [0x80],
                 [0x61, 0xe4, 0xbd, 0x62]]
    cases += [dict(pattern=p, text_bytes=b) for b in raw_cases for p in (".", "�", "你", ".{2}")]
    expected = []
    for case in cases:
        try:
            text = case.get("text") if "text" in case else bytes(case["text_bytes"]).decode(errors="replace")
            if len(case["pattern"].encode()) > 256:
                raise ValueError()
            admission["validate_stop_regex"](case["pattern"])
            length = scope["get_max_seq_length"](case["pattern"])
            match = re.search(case["pattern"], text)
            span = None if match is None else [len(text[:match.start()].encode()),
                len(match.group().encode())]
            expected.append(dict(length=length, match=span))
        except (ValueError, re.error):
            expected.append(dict(error=True))
    process = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                             text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in process.stdout.splitlines()]
    failures = [(c, a, e) for c, a, e in zip(cases, actual, expected) if a != e]
    for row in failures[:20]:
        print(row)
    assert len(actual) == len(expected)
    assert not failures, f"{len(failures)} mismatches"
    bound_cases = len(cases)
    # Explicit, named C++ compatibility limits. They must never be accepted
    # with PCRE2's different semantics; these are not counted as parity cases.
    unsupported = [r"(?a)\w", r"[\S]", r"[[:alpha:]]"]
    for pattern in unsupported:
        re.compile(pattern)
    process = subprocess.run([sys.argv[1]],
        input="".join(json.dumps(dict(pattern=p, text="a")) + "\n" for p in unsupported),
        text=True, capture_output=True, check=True)
    assert [json.loads(line) for line in process.stdout.splitlines()] == [dict(error=True)] * len(unsupported)
    StopLength = scope["get_max_seq_length"]
    # Execute the reference Req methods themselves; anchors must also be checked
    # at intermediate speculative prefixes, even when the full step no longer matches.
    raw = subprocess.check_output(["git", "-C", source, "show",
        f"{PIN}:python/sglang/srt/managers/schedule_batch.py"])
    from types import SimpleNamespace as Obj
    class Finish:
        def __init__(self, matched):
            self.matched = matched
    scope = dict(re=re, Optional=Optional, FINISH_MATCHED_STR=Finish,
                 FINISHED_MATCHED_REGEX=Finish)
    names = {"_stop_match_tail_len", "tail_str", "_locate_str_stop_finished_len", "_check_str_based_finish"}
    nodes = [node for node in ast.walk(ast.parse(raw)) if isinstance(node, ast.FunctionDef)
             and node.name in names]
    for node in nodes:
        exec(compile(ast.Module(body=[node], type_ignores=[]), "pinned-req-regex", "exec"), scope)
    Req = type("Req", (), {name: scope[name] for name in names})
    cases, expected = [], []
    rng = random.Random(20261105)
    for pattern in ("ab", "a[b-c]", "a{2,3}", "a+", "^ab", "ab$", "a.*b$",
                    "(?<=a)b", "a(?=b)", "ab|bc", "", "(?i)AB", r"\babc\b"):
        try:
            admission["validate_stop_regex"](pattern)
        except ValueError:
            continue
        for _ in range(80):
            pieces = [rng.choice(["a", "b", "c", "ab", "ba", " "]) for _ in range(12)]
            steps, count = [], 0
            while count < len(pieces):
                n = min(rng.randint(1, 4), len(pieces) - count)
                steps.append(n)
                count += n
            req = Req()
            req.sampling_params = Obj(stop_strs=[], stop_str_max_len=0,
                stop_regex_strs=[pattern], stop_regex_max_len=StopLength(pattern))
            req.output_ids, req.finished_reason, req.finished_len, req.decoded_text = [], None, None, ""
            req.tokenizer = Obj(decode=lambda ids: "".join(pieces[t] for t in ids))
            trace = []
            for n in steps:
                req.output_ids.extend(range(len(req.output_ids), len(req.output_ids) + n))
                if req._check_str_based_finish(n):
                    trace.append(req.finished_len)
                    break
                trace.append(None)
            cases.append(dict(pattern=pattern, pieces=pieces, steps=steps))
            expected.append(trace)
    process = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                             text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in process.stdout.splitlines()]
    failures = [(c, a, e) for c, a, e in zip(cases, actual, expected) if a != e]
    for row in failures[:10]:
        print(row)
    assert len(actual) == len(expected)
    assert not failures, f"{len(failures)} finish mismatches"
    print(f"{admission_cases} pinned admission, {bound_cases} regex bounds/search and "
          f"{len(cases)} Req speculative finish cases pass; stop_regex.py sha256 "
          + hashlib.sha256(cost).hexdigest())
    return 0


def check_admission(admission):
    """The admission walk over repeated branches, literal/class folding, nested
    and flat ambiguity, repeat products and depth, against the native regex."""
    patterns = ["", "ab", "a*a*b", "a{511}", "a{512}", "(?:a{16}){32}",
        "(?:a{16}){31}", "(?:a|a)+", "(?:a|b)+", "(?:ab|ac)+", "(?:a|[bc])+",
        r"(?:a|\x61)+", "(?=a)a", "(?!a)b", "(?<=a)b", "(?<!a)b", r"(a)\1",
        r"(?P<x>a)(?P=x)", r"(a)(?(1)b|c)", "(?:a?)*", "(?>ab)+", "a++",
        "a{2,3}+", "(?:ab){2,}", "(?:a{0})+", "a{4294967296}", "a{,}",
        "(?x:a #comment\n b)+", "(?x)a #comment\n b+", "[^a]+", "[^é]+",
        r"[\w\W]+", r"(?:\n|\x0a)+", "(?:猫|🙂)+", "(?:🙂a|🙂b)+"]
    atoms = ["a", "ab", "a?", "a+", "a{2}", "a{2,3}", "a|b", "ab|ac",
             "ab|cd", "a|aa", "a|", ".", "[ab]", r"\d", "^", "(?i:a)", "(?>ab)",
             r"\x61", r"\101", r"\N{LATIN SMALL LETTER A}", "[a]", "[^a]", "🙂"]
    for atom in atoms:
        for quantifier in ["", "?", "*", "+", "{0}", "{2}", "{2,4}", "{511}", "{512}", "{2,}", "*+", "+?"]:
            patterns.append(f"(?:{atom}){quantifier}")
            patterns.append(f"({atom}){quantifier}")
        for other in atoms:
            patterns.append(f"(?:{atom})(?:{other})")
    for depth in [31, 32, 63, 64, 65, 66]:
        patterns += ["("*depth + "a" + ")"*depth, "(?:"*depth + "a" + ")"*depth]
    rng = random.Random(999)
    def expression(depth):
        if not depth:
            return rng.choice(atoms)
        parts = [expression(depth-1) for _ in range(rng.randint(1,3))]
        body = rng.choice(["", "|"]).join(parts)
        return "(?:" + body + ")" + rng.choice(["", "?", "*", "+", "{2}", "{2,4}", "{16}"])
    patterns += [expression(2) for _ in range(1000)]
    patterns = list(dict.fromkeys(p for p in patterns if len(p.encode()) <= 256))
    expected = []
    for pattern in patterns:
        try:
            admission["validate_stop_regex"](pattern)
            expected.append(True)
        except (ValueError, OverflowError):
            expected.append(False)
    rows = [dict(pattern=p, text="") for p in patterns]
    output = subprocess.check_output([sys.argv[1]], input="".join(json.dumps(r)+"\n" for r in rows), text=True)
    actual = ["error" not in json.loads(line) for line in output.splitlines()]
    assert len(actual) == len(expected)
    failures = [(p,a,b) for p,a,b in zip(patterns,actual,expected) if a != b]
    assert not failures, failures[:30]
    return len(actual)


if __name__ == "__main__":
    sys.exit(main())
