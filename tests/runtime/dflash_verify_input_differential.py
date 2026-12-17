"""Unchanged SGLang verify-input/host staging, with ForwardBatch/track owners recorded."""
from __future__ import annotations
import ast
import copy
import dataclasses
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from types import SimpleNamespace as NS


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
    path = root / "speculative/dflash_info.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "efbba4a802f364fa5fadc818bab6d1e2babcaa4ab9c436b97af7b4048534125e"
    sys.path.insert(0, str(root.parent.parent))
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
    class SpecInput:
        def __init__(self, **kwargs): self.__dict__.update(kwargs)
    events = []
    def track(batch):
        events.append("track")
        if batch.tracking:
            batch.mamba_track_indices = batch.req_pool_indices + 9
            batch.mamba_track_mask = batch.mamba_track_seqlens = None
    # The actual shared tracking owner is independently tested. Here it records
    # call order and supplies resolved slots before init_new snapshots metadata.
    fake = types.ModuleType("sglang.srt.speculative.spec_utils")
    fake.prepare_mamba_track_for_verify = track
    sys.modules[fake.__name__] = fake
    class ForwardBatch:
        @staticmethod
        def init_new(batch, runner, **kwargs):
            events.append("init_new")
            out = copy.copy(batch)
            out.__dict__.update(kwargs)
            out.positions = batch.spec_info.positions
            return out
    scope = dict(torch=torch, dataclass=dataclasses.dataclass, SpecInput=SpecInput,
                 SpecInputType=NS(DFLASH_VERIFY=1), ForwardMode=ForwardMode,
                 CaptureHiddenMode=CaptureHiddenMode, ForwardBatch=ForwardBatch, _is_npu=False,
                 IdSpaceKind=NS(FULL=0))
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "DFlashVerifyInput")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[])), str(path), "exec"), scope)
    Input = scope["DFlashVerifyInput"]
    worker_path = root / "speculative/dflash_worker_v2.py"
    assert hashlib.sha256(worker_path.read_bytes()).hexdigest() == "287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10"
    cls = next(n for n in ast.parse(worker_path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward_batch_generation")
    start = next(i for i,n in enumerate(method.body) if isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id=="seq_lens_cpu_backup" for t in n.targets))
    staging = compile(ast.fix_missing_locations(ast.Module(body=method.body[start:start+3], type_ignores=[])), str(worker_path), "exec")
    def values(t): return None if t is None else t.flatten().long().tolist()
    def oracle(c):
        n,w,host = c["n"],c["width"],c["host"]
        lengths = torch.arange(n,device=device)+3
        ids = torch.arange(n*w,device=device)+11
        positions = torch.arange(n*w,device=device)+3
        if c["strided"]:
            ids=torch.stack((ids,ids),1)[:,0];positions=torch.stack((positions,positions),1)[:,0]
        batch=NS(forward_mode=ForwardMode.IDLE if c["idle"] else ForwardMode.DECODE,
            seq_lens=lengths, seq_lens_cpu=torch.arange(n)+3 if host==0 else None,
            seq_lens_sum=1234, req_pool_indices=torch.arange(n,device=device)*2,
            tracking=c["tracking"], mamba_track_indices=None,
            mamba_track_mask=torch.ones(n,device=device,dtype=torch.bool),
            mamba_track_seqlens=torch.full((n,),64,device=device))
        original_host=values(batch.seq_lens_cpu) or []
        reserved=torch.arange(n,dtype=torch.int32)+100 if host!=2 else None
        local=dict(batch=batch, block_size=w,draft_input=NS(nxt_kv_lens_cpu=reserved,
            nxt_kv_lens_sum=None if reserved is None else int(reserved.sum())))
        exec(staging,local)
        info=Input(draft_token=ids,positions=positions,draft_token_num=w,
            capture_hidden_mode=CaptureHiddenMode.FULL if c["full"] else CaptureHiddenMode.LAST)
        events.clear()
        result,can_graph=info.prepare_for_verify(batch,NS(model_runner=NS(decode_cuda_graph_runner=None)),defer_metadata_init=True)
        assert events==(["init_new"] if c["idle"] else ["track","init_new"]) and not can_graph
        assert result.seq_lens is lengths and result.input_ids is ids and result.positions is positions
        # CSR query/KV indptr construction; the ID packer records lengths
        # without substituting any arithmetic in generate_attn_arg_prefill.
        packed={}
        def pack(plan,**kw): packed.update(kw)
        _,indptr,qo,_=info.generate_attn_arg_prefill(req_pool_indices=batch.req_pool_indices,
            paged_kernel_lens=lengths,paged_kernel_lens_sum=int(lengths.sum()),
            runner_ids=NS(pack_read_stream=pack),plan=object())
        kv=None
        if c["host_backend"] and not c["idle"]:
            # Host bounds may exceed committed device lengths in overlap.
            kv=values(torch.cat((torch.zeros(1,dtype=torch.int64),result.seq_lens_cpu.cumsum(0))))
        return [result.forward_mode.is_idle(),result.capture_hidden_mode==CaptureHiddenMode.FULL,
            result.return_hidden_states_before_norm,0 if c["idle"] else 1,
            info.num_tokens_per_req,info.num_tokens_for_logprob_per_req,info.topk,
            values(result.input_ids),values(result.positions),values(result.seq_lens),
            values(result.seq_lens_cpu) or [],result.seq_lens_sum,
            values(result.mamba_track_indices),values(result.mamba_track_mask),values(result.mamba_track_seqlens),
            original_host,1234,values(qo),values(packed["seq_lens"]),kv]
    cases=[]
    for n,w,host,idle,tracking,strided,full,host_backend in itertools.product(
            (1,8),(1,8,16),(0,1,2),(False,True),(False,True),(False,True),(False,True),(False,True)):
        if host==2 and host_backend and not idle: continue
        cases.append(dict(device=device,n=n,width=w,host=host,idle=idle,tracking=tracking,
                          strided=strided,full=full,host_backend=host_backend))
    expected=[oracle(c) for c in cases]
    result=subprocess.run([sys.argv[1]],input="".join(json.dumps(c)+"\n" for c in cases),text=True,capture_output=True)
    if result.returncode: raise RuntimeError(result.stderr)
    got=[json.loads(line) for line in result.stdout.splitlines()]
    assert len(got)==len(expected),(len(got),len(expected))
    for c,a,b in zip(cases,got,expected): assert a==b,(c,a,b)
    print(f"{len(cases)} T verify input/host-bound cases exact ({device}); track/runner init are recording boundaries")
    return 0


if __name__ == "__main__": raise SystemExit(main())
