"""Compare the native CLI with upstream memory annotations and unchanged HiCache hooks."""
import argparse
import ast
import contextlib
import hashlib
import io
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

from hicache_args_differential import FILES

# fields/serving.py: --file-storage-path, the file backend's directory.
SERVING = ("fields/serving.py", "17f616d91a10abb11a3618bda3a8a96ad3b8ccc13766233a306a8231a36e0ac8")


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or any(not (Path(root) / "python/sglang/srt/arg_groups" / f).is_file()
                       for f in [*FILES, SERVING[0]]):
        print("QVAC_GRID_TEST_SKIPPED: T argument sources required")
        return 77
    trees = {}
    for name, digest in FILES.items():
        source = (Path(root) / "python/sglang/srt/arg_groups" / name).read_bytes()
        assert hashlib.sha256(source).hexdigest() == digest, name
        trees[name] = ast.parse(source)
    serving = (Path(root) / "python/sglang/srt/arg_groups" / SERVING[0]).read_bytes()
    assert hashlib.sha256(serving).hexdigest() == SERVING[1], SERVING[0]
    parser = argparse.ArgumentParser(add_help=False)
    fields, choices = [], {}
    annotations = [(node, node.target.id) for tree in (trees["fields/memory.py"], ast.parse(serving))
                   for node in ast.walk(tree)
                   if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)]
    for node, name in annotations:
        if not (name.startswith("hicache_") or name in ("enable_hierarchical_cache", "file_storage_path")):
            continue
        fields.append(name)
        annotation, metadata = node.annotation.slice.elts
        kind = annotation.id if isinstance(annotation, ast.Name) else annotation.slice.id
        keywords = {kw.arg: ast.literal_eval(kw.value) for kw in metadata.keywords
                    if kw.arg in ("choices", "aliases")} if isinstance(metadata, ast.Call) else {}
        option = "--" + name.replace("_", "-")
        kwargs = dict(default=ast.literal_eval(node.value), dest=name)
        if kind == "bool":
            kwargs["action"] = "store_true"
        else:
            kwargs["type"] = {"int": int, "float": float, "str": str}[kind]
        if "choices" in keywords:
            kwargs["choices"] = keywords["choices"]
            choices[option] = keywords["choices"]
        parser.add_argument(option, *keywords.get("aliases", []), **kwargs)
    linker = ModuleType("sglang.srt.mem_cache.unified_cache.linker_config")
    linker.UnifiedCacheLinkerConfig = None
    linker.parse_linker_load_options = lambda _: (None, None, None)
    sys.modules[linker.__name__] = linker
    logger = logging.getLogger("hicache-cli-test")
    logger.disabled = True
    ns = dict(Any=object, resolving_view=lambda a: a,
              declare_resolution=lambda a, _source, **updates: vars(a).update(updates),
              use_mla_backend=lambda _: False, logger=logger)
    functions = [n for n in trees["hicache_hook.py"].body if isinstance(n, ast.FunctionDef)]
    exec(compile(ast.Module(body=functions, type_ignores=[]), "T/hicache_hook.py", "exec"), ns)
    context = dict(disaggregation_mode="null", disaggregation_decode_enable_offload_kvcache=False,
                   disaggregation_decode_retraction_backup=None, disaggregation_decode_host_receive_threshold=1.0,
                   dcp_size=1, speculative_algorithm=None, enable_lmcache=False, enable_hisparse=False,
                   enable_unified_memory=False, unified_cache_external_linker_config=None,
                   unified_cache_external_linker_backend="dynamic", enable_linker_mla_dedup=False,
                   enable_unified_cache_external_linker=False)
    cases = [[], ["--enable-hicache"], ["--enable-hierarchical-cache", "--enable-hicache"]]
    for flag, values in choices.items():
        for value in values + ["unknown"]:
            for enabled in ([], ["--enable-hierarchical-cache"]):
                cases.append(enabled + [flag, value])
    for ratio, size, fraction, enabled in itertools.product(
            [None, "-1", "0", "1.2"], [None, "0", "1"], [None, "0", "0.25", "1.1"],
            [[], ["--enable-hicache"]]):
        flags = list(enabled)
        for flag, value in [("--hicache-ratio", ratio), ("--hicache-size", size),
                            ("--hicache-host-memory-fraction", fraction)]:
            if value is not None:
                flags += [flag, value]
        cases.append(flags)
    cases.extend([
        ["--enable-hicache", "--hicache-io-backend", "direct"],
        ["--enable-hicache", "--hicache-host-memory-mode", "buffer_only", "--hicache-storage-backend", "file",
         "--hicache-write-policy", "write_back"],
        ["--enable-hicache", "--hicache-storage-key-scheme", "unified", "--hicache-storage-backend", "file"],
        ["--hicache-storage-prefetch-retry-poll-interval", "9007199254740993",
         "--hicache-storage-head-partition", "-2", "--hicache-storage-prefetch-retry-max-attempts", "0"],
        ["--hicache-ratio", "2.5", "--hicache-ratio=3.5"],
        ["--file-storage-path", "a b/c"],
        ["--enable-hicache", "--hicache-storage-backend", "file", "--file-storage-path", "/hicache dir"],
        ["--file-storage-path"],
    ])
    for value in ["", '{"path":"a b/\\\"c\\\""}', "@relative/config.toml"]:
        cases.append(["--hicache-storage-backend-extra-config", value])
    for flag in ["--hicache-ratio", "--hicache-size", "--hicache-host-memory-fraction"]:
        cases += [[flag], [flag, "garbage"], [flag, "2x"]]
    for flags in cases:
        for resolve in (False, True):
            error = None
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    a = parser.parse_args(flags)
                vars(a).update(context)
                if resolve:
                    ns["handle_hicache_ratio_default"](a)
                    ns["handle_hicache"](a)
                expected = {name: getattr(a, name) for name in fields}
            except (SystemExit, ValueError, NotImplementedError) as exc:
                error = exc
            native = subprocess.run([sys.argv[1]] + (["--resolve-cli"] if resolve else []) +
                                    ["--model", "fixture-model", "--artifacts", "fixture-artifacts"] + flags,
                                    text=True, capture_output=True)
            assert native.returncode in (0, 2), (flags, native.stderr)
            assert bool(native.returncode) == (error is not None), (flags, resolve, error, native.stderr)
            if error is None:
                result = json.loads(native.stdout)
                actual = {name: result[name] for name in fields}
                assert actual == expected, (flags, resolve, expected, actual)
                if "--enable-hicache" in flags:
                    assert "--enable-hierarchical-cache" in result["explicit_server_options"]
                    assert "--enable-hicache" not in result["explicit_server_options"]
    print(f"HiCache CLI: {2 * len(cases)} exact T parse/resolution/wire cases pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
