"""SGLang's capture bucket alignment, with runtime configuration supplied on CPU."""
import ast
import __future__
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root:
        print("QVAC_GRID_TEST_SKIPPED: upstream source required")
        return 77
    source = Path(root) / "python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py"
    if not source.is_file():
        print("QVAC_GRID_TEST_SKIPPED: target decode runner required")
        return 77
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "get_batch_sizes_to_capture")
    ns = dict(DllmConfig=NS(from_server_args=lambda _: None),
              can_defer_cp_decode_attn_tp=lambda: False,
              ceil_align=lambda x, m: (x + m - 1) // m * m,
              get_flags=lambda: NS(capture=NS(enable_torch_compile=False)))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec",
                 __future__.annotations.compiler_flag), ns)
    rows = subprocess.check_output([sys.argv[1], "--dump-alignment"], text=True).splitlines()
    for row in rows:
        alignment, pool, width, csv, native = json.loads(row)
        graph = NS(cuda_graph_config=NS(decode=NS(bs=list(map(int, csv.split(","))))))
        ns.update(get_exec=lambda: NS(graph=graph, overlap=NS(enable_two_batch_overlap=False)),
                  get_cuda_graph_batch_size_alignment=lambda **_: alignment)
        try:
            expected = ns["get_batch_sizes_to_capture"](
                NS(req_to_token_pool=NS(size=pool), server_args=NS()), width)[0]
        except AssertionError:
            expected = None
        assert native == expected, (alignment, pool, width, csv, native, expected)
    print(json.dumps(dict(status="pass", cases=len(rows), source_sha256=
                          hashlib.sha256(source.read_bytes()).hexdigest())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
