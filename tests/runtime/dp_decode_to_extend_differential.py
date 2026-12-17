"""SGLang's scheduler conversion and prepared worker metadata, before MLP padding."""
import ast
from enum import IntEnum, auto
import hashlib
import itertools
import json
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
    srt = Path(root) / "python/sglang/srt"
    sources = {
        "managers/schedule_batch.py": "4493f7dad287c713d68d69bcf4c517eb8ed48be3678a1c92bdaf07aeee37f50a",
        "managers/scheduler_components/dp_attn.py": "608047707bd0f8f73d7b3e46358aa77520da201e684eecc59f7a7b3891b44d54",
        "model_executor/forward_mode.py": "fd163e125055d2e7fe0a88443bd3211035176b17efac00dcd7c3896e41a6e0bc",
    }
    for path, sha in sources.items():
        if not (srt / path).is_file():
            print("SKIP: missing T source " + path)
            return 77
        assert hashlib.sha256((srt / path).read_bytes()).hexdigest() == sha, path
    try:
        import torch
    except ImportError:
        print("SKIP: CPU torch is unavailable")
        return 77
    scope = dict(IntEnum=IntEnum, auto=auto)
    def load(path, cls, method=None):
        node = next(n for n in ast.parse((srt / path).read_text()).body if getattr(n, "name", None) == cls)
        if method:
            node = next(n for n in node.body if getattr(n, "name", None) == method)
        exec(compile("from __future__ import annotations\n" + ast.unparse(node), str(srt / path), "exec"), scope)
        return scope[method or cls]
    Mode = load("model_executor/forward_mode.py", "ForwardMode")
    convert = load("managers/schedule_batch.py", "ScheduleBatch", "convert_decode_to_extend")
    maybe = load("managers/scheduler_components/dp_attn.py", "SchedulerDPAttnAdapter", "maybe_convert_decode_to_extend")
    inputs, expected = [], []
    for mode, extend, graph, coordination, counts, lengths in itertools.product(
            (None, 1, 2, 3, 4), (False, True), (False, True), (False, True),
            (None, [], [3], [3, 12], [0, 3], [3, 0]), ([1], [5, 9, 17])):
        scope["envs"] = NS(SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=NS(get=lambda: coordination))
        batch = None
        if mode is not None:
            reqs = [NS(refresh_fill_ids=lambda: None) for _ in lengths]
            batch = NS(forward_mode=Mode(mode), is_extend_in_batch=extend,
                       can_run_dp_prefill_cuda_graph=graph, global_num_tokens=counts,
                       reqs=reqs, batch_size=lambda: len(lengths), seq_lens_cpu=torch.tensor(lengths),
                       chunked_req=reqs[0], prefill_stats=object(), encoder_swa_reset=None,
                       is_prefill_only=True)
            batch.convert_decode_to_extend = lambda: convert(batch)
        result = maybe(None, batch)
        assert result is batch
        changed = result is not None and int(result.forward_mode) != mode
        if changed:
            assert result.decoding_reqs is result.reqs and result.prefill_stats is None
            assert [r.extend_end for r in result.reqs] == lengths
        expected.append(None if result is None else dict(
            mode=int(result.forward_mode), chunked=result.chunked_req is not None,
            prefill_only=result.is_prefill_only,
            prefix=result.prefix_lens if changed else None,
            lengths=result.extend_lens if changed else None,
            logprob_start=result.extend_logprob_start_lens if changed else None,
            tokens=result.extend_num_tokens if changed else None))
        inputs.append(dict(mode=mode, extend=extend, graph=graph, coordination=coordination,
                           counts=counts, lengths=lengths))
    run = subprocess.run([sys.argv[1], "--convert"], input="\n".join(map(json.dumps, inputs))+"\n",
                         text=True, capture_output=True, check=True)
    actual = list(map(json.loads, run.stdout.splitlines()))
    assert len(actual) == len(expected)
    for case, native, upstream in zip(inputs, actual, expected):
        assert native == upstream, (case, native, upstream)
    print(f"PASS: {len(actual)} T scheduler conversion cases; worker upload/padding and original-plan ownership")
    return 0


if __name__ == "__main__":
    sys.exit(main())
