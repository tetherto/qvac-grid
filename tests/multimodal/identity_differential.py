"""SGLang's actual typed digest against native CPU tensors/metadata/SHM envelope."""
import ast
import dataclasses
from collections import defaultdict
from collections.abc import Mapping
from enum import Enum
import hashlib
import json
from operator import attrgetter
import os
from pathlib import Path
import struct
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    if not source or not Path(source,"python/sglang/srt/multimodal/cache/digest.py").is_file():
        print("QVAC_GRID_TEST_SKIPPED: T source required")
        return 77
    import blake3
    import numpy as np
    import torch
    from PIL import Image
    source = Path(source)
    path = "python/sglang/srt/multimodal/cache/digest.py"
    raw = (source/path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "b39bd0c053abf20b42a7b68da1a1e30889977994fa95e5665b508d48c4aa7dd4", PIN
    # Run every reference digest function unchanged. This test has only dense
    # CPU leaves, so no GPU kernel/transport stub can influence the answer.
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)]
    ns = dict(dataclasses=dataclasses, defaultdict=defaultdict, Mapping=Mapping,
              Enum=Enum, attrgetter=attrgetter, blake3=blake3, np=np, torch=torch,
              Image=Image, struct=struct, _DOMAIN=b"sglang-mm-structured-identity-v1")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), ns)
    digest = ns["structured_digest"]
    cases, expected = [], []
    fp = "sha256:" + "a"*64
    def transport(t):
        return dict(dtype=str(t.dtype).removeprefix("torch."), shape=list(t.shape),
                    data=t.contiguous().reshape(-1).view(torch.uint8).tolist())
    for dtype in [torch.uint8, torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32]:
        for shape in [(4,), (2, 2), (0, 4)]:
            t = torch.arange(4).to(dtype).reshape(shape) if shape[0] else torch.empty(shape, dtype=dtype)
            for hint in [None, 0, 2**64-1]:
                for scope in [None, fp]:
                    for grid in [None, torch.tensor([[1, 2, 2]]), torch.tensor([[1, 1, 4]])]:
                        metadata = {} if grid is None else {"image_grid_thw": grid}
                        value = digest(("multimodal-item-v2", "IMAGE", "NORMAL", scope, hint, t, None, metadata))
                        for rebind in [None, fp]:
                            if rebind and scope is None:
                                final = digest(("processor", rebind, value))
                            else:
                                final = value
                            pads = hashlib.sha256(b"sglang-mm-wide-pad-v1"+final).digest()
                            expected.append(dict(identity=final.hex(), hash=int.from_bytes(final[:8], "big"),
                                pads=[1_000_000+(int.from_bytes(pads[i:i+8], "big") & ((1<<62)-1)) for i in range(0, 32, 8)],
                                namespace="sglang-mm-v1:"+digest((None, (final,))).hex()))
                            cases.append(dict(feature=transport(t), metadata={k: transport(v) for k,v in metadata.items()},
                                              fingerprint=scope, hint=None if hint is None else str(hint), rebind=rebind))
    result = subprocess.run([sys.argv[1]], input="".join(json.dumps(c)+"\n" for c in cases),
                            text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected)
    for i,(a,e) in enumerate(zip(actual, expected)):
        assert a == e, (i, cases[i], a, e)
    print(f"PASS {len(cases)} T identity/shape/dtype/geometry/hint/scope/transport/namespace cases; source SHA256 {hashlib.sha256(raw).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
