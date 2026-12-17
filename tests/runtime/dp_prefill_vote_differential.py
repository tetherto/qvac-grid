"""SGLang's unchanged _local_prefill_cuda_graph_vote against the native DP vote."""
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
        "managers/scheduler_components/dp_attn.py": "608047707bd0f8f73d7b3e46358aa77520da201e684eecc59f7a7b3891b44d54",
        "model_executor/forward_mode.py": "fd163e125055d2e7fe0a88443bd3211035176b17efac00dcd7c3896e41a6e0bc",
    }
    for path, sha in sources.items():
        if not (srt / path).is_file():
            print("SKIP: missing T source " + path)
            return 77
        assert hashlib.sha256((srt / path).read_bytes()).hexdigest() == sha, path
    scope = dict(IntEnum=IntEnum, auto=auto)

    def load(path, name, method=None):
        node = next(n for n in ast.parse((srt / path).read_text()).body
                    if getattr(n, "name", None) == name)
        if method:
            node = next(n for n in node.body if getattr(n, "name", None) == method)
        exec(compile("from __future__ import annotations\n" + ast.unparse(node),
                     str(srt / path), "exec"), scope)
        return scope[method or name]

    Mode = load("model_executor/forward_mode.py", "ForwardMode")
    vote = load("managers/scheduler_components/dp_attn.py", "_local_prefill_cuda_graph_vote")

    class Runner:  # stands in for PrefillCudaGraphRunner; records its query
        _backend_vote_prefill_cuda_graph = None  # non-DSV4 backends
        enable_lora = False
        max_context_size = None
        max_seq_len = None

        def __init__(self, replay):
            self.replay, self.seen = replay, None

        def can_replay_locally(self, **query):
            self.seen = query
            return self.replay

    # Native rejects MoE A2A, HiSparse, TBO and CP before startup.
    scope.update(ForwardMode=Mode, PrefillCudaGraphRunner=Runner,
                 get_moe_a2a_backend=lambda: NS(is_none=lambda: True),
                 uses_ssm_state=lambda config: config.ssm,
                 get_memory=lambda: NS(enable_hisparse=False),
                 get_exec=lambda: NS(overlap=NS(enable_two_batch_overlap=False)),
                 get_cp_strategy=lambda: None)
    modes = (None, Mode.IDLE, Mode.EXTEND, Mode.MIXED, Mode.DECODE,
             Mode.TARGET_VERIFY, Mode.DRAFT_EXTEND_V2)
    inputs, expected = [], []
    # Native prefill graphs are breakable only: a runner implies BREAKABLE.
    for (mode, runner, replay, spec, ssm, logprob, grammar, embeds, replace, mm,
         size, packed) in itertools.product(modes, *[(False, True)] * 9, (1, 3), (False, True)):
        tokens = 7 * size
        batch = None
        if mode is not None:
            reqs = [NS(beam_group=None) for _ in range(size)]
            batch = NS(forward_mode=mode, input_embeds=object() if embeds else None,
                       replace_embeds=object() if replace else None,
                       prefix_lens=[0] * size, return_logprob=logprob, has_grammar=grammar,
                       reqs=reqs, batch_size=lambda size=size: size, seq_lens_cpu=None,
                       multimodal_inputs=[NS(contains_mm_input=lambda: True)] if mm else None)
        fake = Runner(replay) if runner else None
        result = vote(local_batch=batch, num_tokens=tokens, prefill_graph_runner=fake,
                      coordinated_prefill=runner, breakable_prefill=runner,
                      spec_algorithm=NS(is_none=lambda spec=spec: not spec),
                      model_config=NS(ssm=ssm))
        query = None
        if fake is not None and fake.seen is not None:
            seen = fake.seen
            extend = mode in (Mode.EXTEND, Mode.MIXED)
            query = dict(batch_size=seen["batch_size"], num_tokens=seen["num_tokens"],
                         # Native merges multimodal inputs into extend embeddings.
                         input_embeds=seen["input_embeds"] is not None or
                         (extend and seen["contains_mm_inputs"]),
                         replace_embeds=seen["replace_embeds"] is not None,
                         is_target_verify=seen["is_target_verify"], is_mixed=seen["is_mixed"],
                         # Native breakable adapters require packed MIXED bodies.
                         packed_prefill=packed if extend else True)
        expected.append(dict(vote=bool(result), query=query))
        inputs.append(dict(mode=None if mode is None else int(mode), runner=runner,
                           replay=replay, breakable=runner, spec=spec, ssm=ssm,
                           logprob=logprob, grammar=grammar, embeds=embeds,
                           replace=replace, mm=mm, batch_size=size,
                           prefill_reqs=size if packed else size - 1, num_tokens=tokens))
    run = subprocess.run([sys.argv[1], "--prefill-vote"],
                         input="\n".join(map(json.dumps, inputs)) + "\n",
                         text=True, capture_output=True, check=True)
    actual = list(map(json.loads, run.stdout.splitlines()))
    assert len(actual) == len(expected)
    for case, native, upstream in zip(inputs, actual, expected):
        assert native == upstream, (case, native, upstream)
    consulted = sum(e["query"] is not None for e in expected)
    print(f"PASS: {len(actual)} T prefill-vote cases ({consulted} consulted the runner)")


if __name__ == "__main__":
    sys.exit(main())
