"""Uniform snapshot metadata from SGLang's unchanged hybrid backend and scratch helper."""
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from collections import namedtuple


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if not source or not python or not Path(source).is_dir() or not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: upstream source/venv required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import torch
    torch.set_num_threads(1)
    gpu = "--gpu" in sys.argv
    if gpu and not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required")
        return 77
    device = "cuda:0" if gpu else "cpu"
    root = Path(source) / "python/sglang/srt"
    path = root / "layers/attention/hybrid_linear_attn_backend.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "9dc5162155733407afa9641aa26daa8339015fd227a1c40722503d69025c8fea"
    sys.path.insert(0, str(root.parent.parent))
    from sglang.srt.model_executor.forward_mode import ForwardMode
    scope = dict(torch=torch, ForwardMetadata=NS,
                 ForwardStateSlots=namedtuple("ForwardStateSlots", "working track ring"))
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "MambaAttnBackendBase")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    for name in ("_forward_metadata", "forward_state_slots"):
        node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future,node],type_ignores=[])),str(path),"exec"),scope)
    # The positional PP1 scratch helper is independently source-hashed.
    util = root / "layers/attention/linear/utils.py"
    assert hashlib.sha256(util.read_bytes()).hexdigest() == "f0d177dac9e77121cd9fbcf555028ebc18ad722edb1656e05f04ea08118f9a61"
    select = next(n for n in ast.parse(util.read_text()).body
                  if isinstance(n,ast.FunctionDef) and n.name=="select_verify_intermediate_state_indices")
    scope["pp_spec_stable_rows_enabled"] = lambda: False
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future,select],type_ignores=[])),str(util),"exec"),scope)
    # Graph/eager padding bounds belong to the runner. Substitute only those
    # size queries, and execute the original build helper with those bounds.
    import types
    dp = types.ModuleType("sglang.srt.layers.dp_attention")
    dp.get_eager_max_batch_size = lambda size: 32
    dp.get_cuda_graph_max_batch_size = lambda size: 32
    sys.modules[dp.__name__] = dp
    build = next(n for n in ast.parse(util.read_text()).body
                 if isinstance(n,ast.FunctionDef) and n.name=="build_verify_intermediate_state_indices")
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future,build],type_ignores=[])),str(util),"exec"),scope)
    def values(t): return None if t is None else t.flatten().long().tolist()
    def oracle(c):
        n,w,m=c["n"],c["width"],c["mutation"]
        mapping=(torch.arange(32,device=device)*3+m).int()
        requests=(torch.arange(n,device=device)*2+m)%32
        if c["strided"]: requests=torch.stack((requests,requests),1)[:,0]
        b=NS(batch_size=n,logical_forward_mode=ForwardMode.TARGET_VERIFY,
             forward_mode=ForwardMode.TARGET_VERIFY,req_pool_indices=requests,
             mamba_track_indices=torch.arange(n,device=device)+100+m if c["tracking"] else None,
             mamba_track_mask=None,extend_start_loc=None,extend_seq_lens=None,
             input_ids=torch.arange(n*w,device=device),ragged_verify_layout=None,
             spec_info=NS(draft_token_num=w))
        owner=NS(req_to_token_pool=NS(get_mamba_indices=lambda ids:mapping[ids]),
                 _translate_mamba_indices=lambda ids:ids,_replayssm_request_ring=lambda:False,
                 _has_cpu_prefill_track_metadata=lambda batch:False,topk=1)
        owner.forward_metadata=scope["_forward_metadata"](owner,b)
        md=owner.forward_metadata
        slots=scope["forward_state_slots"](owner,n,b.mamba_track_indices)
        scratch=scope["build_verify_intermediate_state_indices"](c["capacity"],device)
        scratch=scope["select_verify_intermediate_state_indices"](scratch,requests,md.mamba_cache_indices>=0,c["capacity"])[:n]
        mapping.add_(7)
        newer=scope["_forward_metadata"](owner,b)
        return [values(md.query_start_loc),values(slots.working),values(slots.track),values(slots.ring),
                values(scratch),values(newer.mamba_cache_indices)]
    cases=[dict(device=device,n=n,width=w,capacity=cap,mutation=m,tracking=t,strided=s)
           for n,w,cap,m,t,s in itertools.product((0,1,8,17),(1,8,16),(4,32),(0,3),(False,True),(False,True))]
    expected=[oracle(c) for c in cases]
    result=subprocess.run([sys.argv[1]],input="".join(json.dumps(c)+"\n" for c in cases),text=True,capture_output=True)
    if result.returncode: raise RuntimeError(result.stderr)
    actual=[json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual)==len(expected)
    for c,a,b in zip(cases,actual,expected): assert a==b,(c,a,b)
    print(f"{len(cases)} T uniform recurrent metadata cases exact ({device}); PP1 snapshot pools")
    return 0


if __name__ == "__main__": raise SystemExit(main())
