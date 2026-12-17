"""Compare native graph schedules with the SGLang function, CPU only."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--upstream-source", type=Path)
    args = parser.parse_args()
    source = args.upstream_source
    if source is None:
        import os
        root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
        if root:
            source = Path(root) / "python/sglang/srt/arg_groups/cuda_graph_hook.py"
    if source is None or not source.is_file():
        print("SKIP: set QVAC_GRID_TEST_UPSTREAM_SOURCE to pinned SGLang source")
        return 77
    # Execute only this dependency-free function; avoid importing the server,
    # Torch, CUDA or platform initialization for a CPU formula check.
    tree = ast.parse(source.read_text())
    name = "generate_decode_cuda_graph_batch_sizes"
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(functions) != 1:
        raise ValueError("upstream graph schedule function not found")
    module = ast.Module(body=functions, type_ignores=[])
    namespace = {"Any": object, "resolving_view": lambda args: args}
    exec(compile(module, str(source), "exec"), namespace)
    result = subprocess.run([str(args.native.resolve()), "--dump"],
                            check=True, capture_output=True, text=True)
    count = 0
    for line in result.stdout.splitlines():
        maximum, speculative, no_padding, actual = json.loads(line)
        flags = SimpleNamespace(
            disable_cuda_graph_padding=bool(no_padding),
            speculative_algorithm="EAGLE" if speculative else None)
        expected = namespace[name](flags, maximum)
        if actual != expected:
            raise AssertionError((maximum, speculative, no_padding, actual, expected))
        count += 1
    if count != 4096:
        raise AssertionError("incomplete schedule sweep")
    print(json.dumps(dict(status="pass", cases=count, maximum_range=[1, 1024],
                          upstream_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
