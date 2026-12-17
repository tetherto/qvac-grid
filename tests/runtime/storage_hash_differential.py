"""HiCache storage page keys and tree node hashes against unchanged upstream code.

The reference hash binding (cpp_utils/hash_binding.cpp) is JIT-built by its own
loader in the reference environment; utils.py helpers and the tree node/backfill
methods are hash-checked and executed unchanged.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import Any, List, Optional

SOURCES = {
    "utils.py": "5139f6708ef2c34e40ee467682fbea86d0f84effed9854551dc30f52172fe8e8",
    "cpp_utils/native_hash.py": "7eb1968b63dd51fcb8952368e7be453e6cb04328651c3b0f7bf2e101777a15b1",
    "cpp_utils/hash_binding.cpp": "8a329072343c0ea254893613fff6fde2bbe1c3a64966f9cf559b0944c6693245",
    "unified_cache/unified_tree_core.py": "9083c5918731b00644cff73eabb656b46cf9acf2c0b237f997220b53d481c583",
}
UTILS = {"get_hash_str", "storage_namespace_seed", "get_storage_hash_str",
         "compute_node_hash_values", "split_node_hash_value"}


class Key(list):
    """The RadixKey surface read by the hash helpers."""

    def __init__(self, tokens, extra_key=None, cache_salt=None):
        super().__init__(tokens)
        self.extra_key, self.cache_salt = extra_key, cache_salt


def load_t(base: Path):
    ns: dict[str, Any] = {}
    for name, digest in SOURCES.items():
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"T source changed: {name}")
    spec = importlib.util.spec_from_file_location("t_native_hash", base / "cpp_utils/native_hash.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native.__file__ = str(base / "cpp_utils/native_hash.py")
    ns.update(hashlib=hashlib, List=List, Optional=Optional, Any=Any,
              get_native_hash=native.get_native_hash)
    raw = (base / "utils.py").read_text()
    nodes = [n for n in ast.parse(raw).body if getattr(n, "name", None) in UTILS]
    assert {n.name for n in nodes} == UTILS
    exec(compile(ast.Module(nodes, []), "utils.py", "exec"), ns)
    raw = (base / "unified_cache/unified_tree_core.py").read_text()
    methods = {}
    for cls in ast.parse(raw).body:
        if getattr(cls, "name", None) in {"UnifiedTreeNode", "UnifiedTreeCore"}:
            for m in cls.body:
                if getattr(m, "name", None) in {"get_last_hash_value", "get_prefix_hash_values",
                                                "backfill_missing_hash_values"}:
                    methods[(cls.name, m.name)] = m
    assert len(methods) == 5, sorted(methods)
    for (cls, name), m in methods.items():
        local: dict[str, Any] = {}
        exec(compile(ast.Module([m], []), "unified_tree_core.py", "exec"),
             {**ns, "Optional": Optional}, local)
        ns[f"{cls}.{name}"] = local[name]
    return ns


def error_name(exc: BaseException) -> str:
    if isinstance(exc, IndexError):
        return "out_of_range"
    if isinstance(exc, ValueError):
        return "invalid_argument"
    raise exc


def hash_cases(rng: random.Random, ns):
    cases, expected = [], []

    def tokens():
        kind = rng.randrange(5)
        n = rng.choice([0, 1, 2, 3, 7, 16, 33, 64, 130])
        if kind == 0:
            return [rng.randrange(0, 200_000) for _ in range(n)]
        if kind == 1:
            return [rng.choice([0, 1, 2**32 - 1, 2**32, 2**40 + 5, 2**63 - 1]) for _ in range(n)]
        if kind == 2 and n:
            out = [rng.randrange(0, 1000) for _ in range(n)]
            out[rng.randrange(n)] = 2**32 + rng.randrange(1000)
            return out
        if kind == 3 and n:
            out = [rng.randrange(0, 1000) for _ in range(n)]
            out[rng.randrange(n)] = -rng.randrange(1, 5)
            return out
        return [rng.randrange(0, 2**31) for _ in range(n)]

    priors = [None, "", hashlib.sha256(b"a").hexdigest(), hashlib.sha256(b"b").hexdigest().upper(),
              "ab" * 31]
    for _ in range(600):
        t, prior, page = tokens(), rng.choice(priors), rng.choice([None, 1, 2, 4, 16, 64, 0])
        cases.append(dict(op="hash", tokens=t, prior=prior, page=page))
        try:
            expected.append(ns["get_hash_str"](t, prior, page_size=page))
        except Exception as exc:  # noqa: BLE001 - mapped to the C++ exception family
            expected.append({"error": error_name(exc)})
    names = [None, "", "lora-1", "é漢", "a\x00b", "x" * 300]
    for extra in names:
        for salt in names:
            cases.append(dict(op="seed", extra=extra, salt=salt))
            expected.append(ns["storage_namespace_seed"](extra, salt))
    for _ in range(300):
        t = [rng.randrange(0, 2**33) for _ in range(rng.choice([0, 1, 5, 32, 64]))]
        extra, salt, page = rng.choice(names), rng.choice(names), rng.choice([1, 4, 16])
        prior = rng.choice([None, "", hashlib.sha256(b"p").hexdigest()])
        cases.append(dict(op="storage", tokens=t, extra=extra, salt=salt, prior=prior, page=page))
        expected.append(ns["get_storage_hash_str"](Key(t, extra, salt), prior, page_size=page))
    for _ in range(200):
        page = rng.choice([1, 2, 16])
        h = None if rng.random() < 0.1 else [hashlib.sha256(bytes([i])).hexdigest()
                                             for i in range(rng.randrange(0, 9))]
        length = rng.randrange(0, 12) * (1 if rng.random() < 0.8 else page)
        cases.append(dict(op="split", hash=h, len=length, page=page))
        a, b = ns["split_node_hash_value"](h, length, page)
        expected.append([a, b])
    return cases, expected


def tree_cases(rng: random.Random):
    cases = []
    for trial in range(120):
        page = rng.choice([1, 2, 4, 16])
        prefixes = [[rng.randrange(0, 2**33 if rng.random() < 0.2 else 50_000)
                     for _ in range(page * rng.randrange(1, 4))] for _ in range(3)]
        inserts = []
        for _ in range(rng.randrange(1, 9)):
            key = list(rng.choice(prefixes))
            key += [rng.randrange(0, 50_000) for _ in range(page * rng.randrange(0, 4))]
            if not key:
                continue
            inserts.append(dict(key=key, extra=rng.choice(["", "", "ns-a", "ns-b"])))
        storage = trial % 3 != 2
        cases.append(dict(op="tree", page=page, storage=storage, inserts=inserts,
                          backfill=not storage and trial % 2 == 0))
    return cases


def check_tree(case, got, ns):
    nodes = {n["id"]: n for n in got["nodes"]}
    roots = [n for n in nodes.values() if n["parent"] is None]
    assert len(roots) == 1 and roots[0]["hash"] == [] and roots[0]["key"] == []
    mock = {}

    def t_node(nid):
        if nid in mock:
            return mock[nid]
        n = nodes[nid]
        parent = None if n["parent"] is None else t_node(n["parent"])
        node = NS(parent=parent, key=Key(n["key"], n["extra"], None), children={},
                  hash_value=[] if parent is None else None)
        if parent is not None:
            parent.children[nid] = node
        mock[nid] = node
        return node

    for nid in nodes:
        t_node(nid)
    root = mock[roots[0]["id"]]
    hashed = case["storage"] or case["backfill"]
    if hashed:
        core = NS(root_node=root, page_size=case["page"])
        filled = ns["UnifiedTreeCore.backfill_missing_hash_values"](core)
        assert got["filled"] in (-1, filled), (got["filled"], filled)
    for nid, n in nodes.items():
        node = mock[nid]
        want = node.hash_value if hashed else ([] if node is root else None)
        assert n["hash"] == want, (case, nid, n["hash"], want)
        node.hash_value = n["hash"]
    for nid, n in nodes.items():
        node = mock[nid]
        assert n["last"] == ns["UnifiedTreeNode.get_last_hash_value"](node)
        assert n["prefix"] == ns["UnifiedTreeNode.get_prefix_hash_values"](node, node.parent)
        assert n["own"] == (node.hash_value or [])
        if hashed and node is not root:
            # Chain property: the node's pages continue the full root path.
            path, cur = [], node
            while cur is not root:
                path = list(cur.key) + path
                cur = cur.parent
            full = ns["get_storage_hash_str"](Key(path, node.key.extra_key), None,
                                              page_size=case["page"])
            assert n["prefix"] + n["hash"] == full, (case, nid)
    return 1


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    base = Path(root or ".") / "python/sglang/srt/mem_cache"
    if not root or not all((base / f).is_file() for f in SOURCES):
        print("QVAC_GRID_TEST_SKIPPED: T sources missing")
        return 77
    try:
        import torch  # noqa: F401 - the loader builds through torch.utils.cpp_extension
        from sglang.srt.utils import cpp_extension_loader  # noqa: F401
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: T environment (torch, sglang) missing")
        return 77
    if "TORCH_EXTENSIONS_DIR" not in os.environ and os.environ.get("TMPDIR"):
        os.environ["TORCH_EXTENSIONS_DIR"] = str(Path(os.environ["TMPDIR"]) / "torch_extensions")
    # The reference JIT binding needs OpenSSL headers; the shared build-deps
    # prefix may supply them.
    deps = os.environ.get("QVAC_GRID_BUILD_DEPS_PREFIX")
    if deps:
        for var, subdirs in (("CPATH", ("include", "include/x86_64-linux-gnu")),
                             ("LIBRARY_PATH", ("lib", "lib/x86_64-linux-gnu"))):
            found = [str(Path(deps) / d) for d in subdirs if (Path(deps) / d).is_dir()]
            os.environ[var] = os.pathsep.join(found + [p for p in [os.environ.get(var)] if p])
    ns = load_t(base)
    try:
        ns["get_hash_str"]([1, 2, 3], None)
    except RuntimeError as exc:
        cause = exc.__cause__ or exc
        print(f"QVAC_GRID_TEST_SKIPPED: T native hash extension unavailable: {str(cause)[-300:]}")
        return 77
    rng = random.Random(20261119)
    cases, expected = hash_cases(rng, ns)
    trees = tree_cases(rng)
    run = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases + trees),
                         text=True, capture_output=True, check=True)
    lines = run.stdout.splitlines()
    assert len(lines) == len(cases) + len(trees), (len(lines), run.stderr)
    for case, line, want in zip(cases, lines, expected):
        got = json.loads(line)
        assert got == want, (case, got, want)
    nodes = 0
    for case, line in zip(trees, lines[len(cases):]):
        got = json.loads(line)
        check_tree(case, got, ns)
        nodes += len(got["nodes"])
    print(f"HiCache storage keys: {len(cases)} exact T cases, {len(trees)} trees ({nodes} nodes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
