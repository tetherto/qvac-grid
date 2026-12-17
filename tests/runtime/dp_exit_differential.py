"""SGLang's hash-checked exit decisions and stage completion, including deferred lifetime."""
import ast
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS
from dp_residual_differential import Tensor


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    base = Path(root or "") / "python/sglang/srt/layers/layer_boundary"
    if not root or not (base / "exit.py").is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE unavailable")
        return 77
    hashes = {
        "exit.py": "1b3dc89f589689afc98bd6b29db843ed797ec5253fb7ef96d5f2a9e1d8387018",
        "contracts.py": "0ffb2e1b74d4669e6198eae2f1960ba4d83e7b69520bab7b253fd2fb68a99b9c",
        "stage.py": "3cc85c33d73e8bd219a0dd086dbef6c15f8a1f10837aa5d7f42cf000d484ba42",
        "output.py": "52162c22b80e0f426c1b9148863262823bfd95679ed5edf6b6a329aa12310cef",
        "residual/stream.py": "03528f6343f3afdab14e6a523f6bfa304c63143104f13e43a6b7fb205f2f4e2a",
    }
    class Struct:
        def __init_subclass__(cls, **kwargs):
            kwargs.setdefault("frozen", any(getattr(getattr(b, "__dataclass_params__", None), "frozen", False) for b in cls.__bases__))
            dataclass(cls, **kwargs)
    class SumGroup(Enum):
        TP = auto()
    class BatchVariant(Enum):
        ORDINARY = 0
        CONTEXT_PARALLEL = 1
        INPUT_SCATTERED = 2
        SEQUENCE_PARALLEL = 3
        UNPADDED = 4
    class StageKind(Enum):
        ATTENTION = auto()
        FFN = auto()
    class Group:
        def all_reduce(self, h): return h
    group = Group()
    scope = dict(torch=NS(Tensor=Tensor), dataclass=dataclass, msgspec=NS(Struct=Struct),
                 partial=partial, SumGroup=SumGroup, StageKind=StageKind, BatchVariant=BatchVariant)
    def load(name, wanted=None):
        p = base / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes[name], name
        nodes = [n for n in ast.parse(p.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and (wanted is None or n.name in wanted)]
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module([future, *nodes], type_ignores=[])), str(p), "exec"), scope)
    load("output.py")
    load("residual/stream.py")
    load("contracts.py", {"ExitFacts"})
    load("exit.py")
    load("stage.py", {"StageBoundary"})

    def run(c):
        events = []
        def event(name, result): events.append(name); return result
        x = Tensor([] if c["empty"] else [1, 2, 3])
        stream = scope["ResidualStream"](x * 10 if c["residual"] else None)
        mode = NS(maximum=c["max"])
        mode.is_max_len = lambda: mode.maximum
        batch = NS(residual_stream=stream, dp_padding_mode=mode, input_ids=x)
        forward = NS(defer_moe_finalize=c["outer"])
        class Scoped:
            def __init__(self, value): self.value = value
            def __enter__(self):
                self.previous = forward.defer_moe_finalize
                forward.defer_moe_finalize = self.value
            def __exit__(self, *args): forward.defer_moe_finalize = self.previous
        forward.scoped = lambda defer_moe_finalize: Scoped(defer_moe_finalize)
        update = NS(is_plain_add=True, applied_at_exit=c["write"], outlives_layer=True,
                    writes_stream=False, quantized_sum=True, bind=None,
                    update=lambda h, r: event("update", h + r))
        def bind_update(u, b, context=None):
            events.append("bind")
            assert context == 17
            return u
        scope["bind_update"] = bind_update
        custom = NS(run=lambda h, forward_batch: event("custom", h * 5),
                    can_defer=(lambda b: event("custom_defer", c["custom"] == 2)) if c["custom"] > 0 else None) if c["custom"] >= 0 else None
        out = NS(group=SumGroup.TP if c["group"] else None, update=update,
                 always_partial=c["partial"], may_defer_to_next=c["may_defer"],
                 may_reduce_scatter=c["may_rs"], may_reduce_scatterv=c["may_rsv"],
                 transform=NS(apply=lambda h: event("transform", h * 7)) if c["transform"] else None,
                 sum_impl=custom)
        path = NS(output=out, returns_over_dp=c["return_dp"], writes_at_handoff=c["handoff"],
                  output_move_completes_sum=c["move_sum"],
                  output_move=lambda hidden_states, residual, forward_batch: (event("move", hidden_states * 11), residual))
        plan = NS(path_for=lambda b: path, terminal=c["terminal"], finishes_directly=c["direct"],
                  _speculative_algo=NS(is_eagle=lambda: c["eagle"]),
                  fusions=NS(can_defer_finalize=lambda *a: event("finalize_check", c["finalize"]),
                             can_defer_all_reduce=lambda *a: event("fusion_check", c["fusion"])) if c["fusions"] else None)
        parallel = NS(tp_size=2 if c["tp"] else 1, moe_ep_size=2 if c["hybrid"] else 1,
                      moe_tp_size=2 if c["hybrid"] else 1, tp_group=group)
        scope.update(get_parallel=lambda: parallel, get_forward=lambda: forward,
                     get_lora=lambda: NS(enable_lora=c["lora"]),
                     get_exec=lambda: NS(comm=NS(enable_quant_communications=c["quant"])),
                     envs=NS(SGLANG_SHARED_EXPERT_TP1=NS(get=lambda: c["shared"])),
                     get_moe_a2a_backend=lambda: NS(is_none=lambda: not c["a2a"]),
                     post_experts_reduction_group=lambda: group if c["post_tp"] else None,
                     is_dp_attention_enabled=lambda: c["dp"], is_enable_moe_cp_allgather=lambda: c["cp"],
                     can_merge_post_experts_all_reduce=lambda: c["merge"],
                     post_experts_sum_is_one_all_reduce=lambda: c["single"],
                     should_use_dp_reduce_scatterv=lambda: c["rsv"],
                     can_use_dp_reduce_scatter=lambda: event("can_rs", c["can_rs"]),
                     _ffn_has_tokens=lambda b: event("tokens", not c["empty"]),
                     flashinfer_ar_fusion_applies=lambda n: event("flash", c["flash"]),
                     aiter_ar_fusion_applies=lambda *a: event("aiter", c["aiter"]),
                     _sum_group=lambda g: group,
                     sum_output=lambda h, g, b, may_quantize: event("sum_quant" if may_quantize else "sum", h * 3),
                     all_reduce_to_dp_local=lambda g, b, h: event("reduce_local", h * 23),
                     stream_of=lambda b: stream)
        def scatter(*args): pass
        def rs(*args): pass
        def rsv(*args): pass
        def to_local(step, b, h):
            name, scale = ("scatter", 13) if step is scatter else ("rs", 17) if step is rs else ("rsv", 19)
            return event(name, h * scale)
        scope.update(_dp_scatter_step=scatter, dp_reduce_scatter=rs, dp_reduce_scatterv=rsv, to_dp_local=to_local)
        kind = StageKind.FFN if c["ffn"] else StageKind.ATTENTION
        path.exit = scope["exit_facts"](kind, plan, BatchVariant(c["variant"]), path)
        facts = path.exit
        plan.output = scope["ExitPolicy"](plan)
        declaration = NS(kind=kind, row_transport=None)
        stage = scope["StageBoundary"](plan, declaration=declaration)
        error, value, pending, owed, selected = False, None, False, False, False
        try:
            if c["mode"] == 0: output = stage.complete_now(x, batch, already_reduced=c["reduced"], update_context=17)
            elif c["mode"] == 1: output = stage.finish(x, batch, update_context=17)
            else:
                invocation = stage.exit(batch, update_context=17)
                if c["ffn"]:
                    selected = invocation.defer_moe_finalize
                    with invocation:
                        events.append("scope_true" if forward.defer_moe_finalize else "scope_false")
                        if c["throw"]: raise RuntimeError("body")
                        mode.maximum = False
                        class Final(scope["DeferredFinalize"]):
                            def complete(self): return event("finalize", x * 29)
                        output = invocation.finish(Final() if c["handoff_value"] else x)
                else: output = invocation.finish(x)
            pending = stream.pending is not None
            owed = pending and stream.pending.owed is not None
            value = stream.complete(output).data
        except (RuntimeError, ValueError, TypeError, AssertionError): error = True
        return dict(facts=[facts.writes_residual, facts.may_defer_sum, facts.defers_mixer_sum,
                          facts.sum_in_reduce_scatter, facts.sum_left_to_next_input is not None,
                          facts.reduce_scatterv, facts.single_sum, facts.fused_consumer_sum],
                    error=error, events=events, value=value, residual=stream.residual.data if stream.residual is not None else None,
                    pending=pending, owed=owed, selected=selected, scope=forward.defer_moe_finalize)

    flags = "empty residual outer max terminal direct write group partial may_defer may_rs may_rsv return_dp handoff move_sum transform can_rs flash aiter fusions finalize fusion tp hybrid dp cp merge eagle single rsv lora shared a2a quant post_tp ffn reduced throw handoff_value".split()
    default = dict.fromkeys(flags, False)
    default.update(mode=2, variant=0, custom=-1, group=True, residual=True, ffn=True, tp=True, single=True, may_defer=True)
    cases = []
    # Full decision matrix for ordinary DP completion, followed by randomized
    # fixed-fact combinations and public stage finish/operation paths.
    vary = "max terminal write may_defer may_rs may_rsv return_dp can_rs rsv empty".split()
    for bits in itertools.product((False, True), repeat=len(vary)):
        cases.append(dict(default, dp=True, **dict(zip(vary, bits))))
    rng = random.Random(999)
    for i in range(6000):
        c = dict(default, **{k: bool(rng.randrange(2)) for k in flags})
        c.update(mode=i % 3, variant=i % 5, custom=rng.choice((-1, 0, 1, 2)), group=True)
        # Factory-valid output declarations: finalize handoffs and mixer
        # partials are consumer-written; writes at exit finish at the producer.
        if c["write"]:
            c.update(may_defer=False, finalize=False, partial=False, handoff_value=False)
        if not c["ffn"]: c.update(write=False, handoff_value=False)
        if c["partial"]: c["group"] = True
        cases.append(c)
    proc = subprocess.run([sys.argv[1]], input="".join(json.dumps(c)+"\n" for c in cases), text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual) == len(cases), proc.stderr
    for i, (case, got) in enumerate(zip(cases, actual)):
        want = run(case)
        assert got == want, (i, case, got, want)
    print(f"PASS {len(cases)} T exit policy/stage completion cases")
    return 0


if __name__ == "__main__": sys.exit(main())
