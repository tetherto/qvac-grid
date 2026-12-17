"""Run SGLang's logical-mode property and hybrid dispatch unchanged on CPU."""
import ast
from enum import IntEnum, auto
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root:
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE is not set")
        return 77
    root = Path(root) / "python/sglang/srt"
    hashes = {
        "model_executor/forward_mode.py": "fd163e125055d2e7fe0a88443bd3211035176b17efac00dcd7c3896e41a6e0bc",
        "model_executor/forward_batch_info.py": "365011fc591cebe6fbe8e9fc1536bb7f2614f2819536c17ad6dbd49661f30759",
        "layers/attention/hybrid_linear_attn_backend.py": "9dc5162155733407afa9641aa26daa8339015fd227a1c40722503d69025c8fea",
    }
    trees = {}
    for path, digest in hashes.items():
        if not (root / path).is_file():
            print("SKIP: missing T source " + path)
            return 77
        source = (root / path).read_bytes()
        assert hashlib.sha256(source).hexdigest() == digest, path
        trees[path] = ast.parse(source)
    scope = dict(IntEnum=IntEnum, auto=auto)
    for path, name, method in (
        ("model_executor/forward_mode.py", "ForwardMode", None),
        ("model_executor/forward_batch_info.py", "ForwardBatch", "logical_forward_mode"),
        ("layers/attention/hybrid_linear_attn_backend.py", "HybridLinearAttnBackend", "forward"),
    ):
        cls = next(n for n in trees[path].body if isinstance(n, ast.ClassDef) and n.name == name)
        cls.decorator_list = []
        if method:
            cls.bases = []
            cls.body = [n for n in cls.body if getattr(n, "name", None) == method]
        exec(compile("from __future__ import annotations\n" + ast.unparse(cls), str(root / path), "exec"), scope)
    class Tensor:
        shape = (2, 6)
        def new_empty(self, *args):
            return None
    mode = scope["ForwardMode"]
    # Native retains the SPLIT_PREFILL wire value; compare reference modes by
    # name, so DLLM_EXTEND (8 in the reference, 9 native) is not confused with
    # that value.
    def native_value(value):
        return 9 if value.name == "DLLM_EXTEND" else int(value)
    count = 0
    for physical in mode:
        for original in (None, *mode):
            batch = scope["ForwardBatch"]()
            batch.forward_mode, batch._original_forward_mode = physical, original
            runner = scope["HybridLinearAttnBackend"]()
            runner._is_full_attn = lambda layer, _: layer.layer_id == 0
            traces = ["", ""]
            def record(phase):
                def call(layer, *args, **kwargs):
                    traces[layer.layer_id] += phase + ","
                return call
            runner.forward_decode, runner.forward_extend = record("decode"), record("extend")
            for layer_id in (0, 1):
                layer = NS(layer_id=layer_id, num_v_heads=1, head_v_dim=4, tp_q_head_num=2, v_head_dim=4)
                runner.forward(q=Tensor(), mixed_qkv=Tensor(), layer=layer, forward_batch=batch)
            expected = f"{native_value(batch.logical_forward_mode)}|{traces[0]}|{traces[1]}"
            actual = subprocess.check_output([sys.argv[1], "--logical-dispatch",
                str(native_value(physical)), str(native_value(original) if original is not None else 0)], text=True).strip()
            assert actual == expected, (physical, original, actual, expected)
            count += 1
    print(f"T logical mode and full/linear dispatch exact: {count} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
