"""SGLang's hash-checked read/prepare oracle; check values, errors and callback order."""
import ast
from dataclasses import dataclass, replace
from enum import Enum, auto
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from dp_residual_differential import Tensor


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    base = Path(root or "") / "python/sglang/srt/layers/layer_boundary"
    if not root or not (base / "prepare.py").is_file():
        print("SKIP: QVAC_GRID_TEST_UPSTREAM_SOURCE unavailable")
        return 77
    hashes = {
        "residual/__init__.py": "a004dc32be1dd7ee304ac7909c09aab91fcdfe367b7f3874ab9d8c592ac9f2f8",
        "residual/add_norm.py": "697c2f4c9d1ad727139afb7541a42488ae5c8bd529e4b48dd1db874e60c6bdce",
        "output.py": "52162c22b80e0f426c1b9148863262823bfd95679ed5edf6b6a329aa12310cef",
        "residual/stream.py": "03528f6343f3afdab14e6a523f6bfa304c63143104f13e43a6b7fb205f2f4e2a",
    }
    # prepare.py is hashed separately, not imported from an installed wheel.
    hashes["prepare.py"] = "1a6d490c8f57ed2b756539aac2abac0234a721b45a51754fc3ea035e06fa9171"
    class Struct:
        def __init_subclass__(cls, **kwargs):
            kwargs.setdefault("frozen", any(getattr(getattr(b,"__dataclass_params__",None),"frozen",False) for b in cls.__bases__))
            dataclass(cls, **kwargs)
    class SumGroup(Enum):
        ATTN_TP = auto()
        MOE_OUTPUT = auto()
        TP = auto()
    groups = {g: object() for g in SumGroup}
    plain = NS(is_plain_add=True)
    scope = dict(torch=NS(Tensor=Tensor), dataclass=dataclass, PLAIN_ADD=plain,
                 NORM_READOUT=None, SumGroup=SumGroup, _sum_group=groups.__getitem__,
                 msgspec=NS(Struct=Struct, structs=NS(replace=replace)))
    def load(name, wanted=None):
        p=base/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[name], name
        nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and (wanted is None or n.name in wanted)]
        future=ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0)
        exec(compile(ast.fix_missing_locations(ast.Module([future,*nodes],type_ignores=[])),str(p),"exec"),scope)
    load("output.py")
    load("residual/stream.py")
    load("residual/__init__.py",{"bind_read"})
    load("residual/add_norm.py",{"NormReadout","NormQuantReadout","UnfusedNormReadout","_update_and_read_residual_plain"})
    scope["_norm_quant_kernel"] = lambda fmt: lambda norm,h,r,post: norm.quant(h,r,post,fmt)
    class GatheredInput:
        def __init__(self,value):self.value=value
    scope["GatheredInput"]=GatheredInput
    scope["_is_npu"]=False
    load("prepare.py",{"_run_entry","_run_read_fusions","_update_read","_reduce_update_read"})
    def run(c):
        events=[]
        x=Tensor([] if c["empty"] else [1,2,3]);r=x*10 if c["residual"] else None
        def update(h,r):events.append("update");return h+r*2 if r is not None else h*2
        def gather_residual(r):events.append("gather_residual");return r*2
        update=NS(is_plain_add=c["plain"],update=update,quantized_sum=True,gather_residual_attn_tp=gather_residual)
        read=scope[{"norm":"NormReadout","quant":"NormQuantReadout","unfused":"UnfusedNormReadout"}[c["read"]]]()
        class Norm:
            def __call__(self,h,r=None,post=None):
                events.append("norm_add" if r is not None else "norm")
                summed=h+r if r is not None else h
                if r is not None and post is not None:summed=summed+post
                return (summed*2,summed) if r is not None else summed*2
            def quant(self,h,r,post,fmt):
                result=self(h,r,post)
                out,res=(result if r is not None else (result,h))
                return ((res*2,res*3) if fmt else out),res
        norm=Norm();options=dict(quant_format="fp8" if c["quant"] else "",post_residual_addition=x*100 if c["post"] else None)
        error=False;result=None;gathered=False
        try:
            if c["mode"]=="read":
                result=read.read(x,norm,**options) if c["unary"] else read.update_and_read(update,x,r,norm,**options)
            elif c["mode"]=="bind":
                read=NS(**vars(read),**{n:getattr(read,n) for n in ("is_plain_norm","reads_after_attn_tp_gather")},
                        bind=None,completing_fusions=(),gathering_reads=())
                fused=NS(completes=SumGroup.ATTN_TP,scatters=False,reads=False,carried=False,accepts_update=None)
                read.completing_fusions=(fused,)
                changed=NS(**vars(fused));bound=NS(**dict(vars(read),completing_fusions=(changed,)))
                m=c["mutation"]
                if m==1:bound.is_plain_norm=not bound.is_plain_norm
                if m==2:bound.reads_before_dp_gather=True
                if m==3:bound.reads_after_attn_tp_gather=True
                if m==4:bound.completing_fusions=()
                if m==5:bound.gathering_reads=(None,)
                if m==6:changed.completes=SumGroup.MOE_OUTPUT
                if m==7:changed.scatters=True
                if m==8:changed.reads=True
                if m==9:changed.carried=True
                if m==10:changed.accepts_update=lambda u:True
                def bind(b,ctx):events.append("bind");return bound
                read.bind=bind;scope["bind_read"](read,NS());result=x,r
            elif c["mode"]=="reduce":
                def fusion(h,r,b,*args,**kw):
                    events.append("fusion")
                    if not c["fuse"]:return None
                    return (x*7,r) if c["fused_read"] else x*7
                fused=NS(reads=c["fused_read"],accepts_update=(lambda u:True) if c["accepts"] else None,run=fusion)
                read=NS(read=read.read,update_and_read=read.update_and_read,completing_fusions=(fused,))
                def legacy(h,r,b):events.append("legacy");return (h*11,r) if c["move"] else None
                def sum_value(h,b,may_quantize):events.append("sum_quantized" if may_quantize else "sum");return h*3
                scope["attn_tp_all_reduce"]=sum_value
                result=scope["_reduce_update_read"](x,r,NS(),norm,gathers_residual=c["gather"],fusions=(legacy,),read_fusion_indices=(0,),read=read,update=update,**options)
            elif c["mode"]=="update":
                def init(h):events.append("init");return h*2
                read=NS(**{n:getattr(read,n) for n in ("read","update_and_read")},init_residual=init,gathering_reads=())
                def move(h,r):events.append("move");return h*3,r*3 if r is not None else x*7
                def gather(h,r,n):events.append("gather");return h*5,r
                read.gathering_reads=(gather,)
                result=scope["_update_read"](x,r,NS(),norm,pre_move=move if c["move"] else None,enters_stack=c["enters"],read=read,read_gather_indices=(0,) if c["gather"] else (),update=update,**options)
                if isinstance(result[0],GatheredInput):result=(result[0].value,result[1]);gathered=True
            else:
                group=groups[SumGroup.ATTN_TP]
                groups[SumGroup.MOE_OUTPUT]=group if c["alias"] else object()
                other=groups[SumGroup.MOE_OUTPUT]
                expected={0:None,1:SumGroup.ATTN_TP,2:SumGroup.MOE_OUTPUT}[c["expected"]]
                def complete(h):events.append("complete");return h*3
                class Finalize(scope["DeferredFinalize"]):
                    completion_group=SumGroup.MOE_OUTPUT
                    def complete(self):return complete(x)
                kind=c["kind"];output=x;pending=None
                if kind in ("partial","local"):
                    output=scope["UnreducedOutput"](x,group,reduce_to_dp_local=complete if kind=="local" else None,complete_sum=complete if kind=="partial" else None)
                elif kind=="finalize":output=Finalize()
                elif kind in ("declared","custom","completed"):
                    owed=None if kind=="completed" else scope["DeclaredSum"](SumGroup.ATTN_TP,complete if kind=="custom" else None)
                    pending=NS(owed=owed,complete=lambda:complete(x))
                def fusion(h,r,b,*args,**kw):
                    events.append("fusion")
                    if not c["fuse"]:return None
                    return (x*7,r) if c["fused_read"] else x*7
                fused=NS(completes=SumGroup.ATTN_TP,scatters=False,reads=c["fused_read"],carried=True,
                         accepts_update=(lambda u:True) if c["accepts"] else None,run=fusion)
                read=NS(**{n:getattr(read,n) for n in ("is_plain_norm","reads_before_dp_gather","reads_after_attn_tp_gather","read","update_and_read")},bind=None,completing_fusions=(fused,),gathering_reads=())
                def bind(b,ctx):
                    events.append("bind")
                    def bound_run(*a,**kw):events.append("bound");return fusion(*a,**kw)
                    return NS(**dict(vars(read),bind=None,completing_fusions=(NS(**dict(vars(fused),run=bound_run)),)))
                if c["bind"]:read.bind=bind
                def step(name):
                    def invoke(h,r,b,n,*,read=read,update,**kw):
                        events.append(name);return read.update_and_read(update,h,r,n,**kw)
                    return invoke
                result=scope["_run_entry"](output,r,NS(),norm,step=step("step"),completed_step=step("completed"),written_step=step("written"),written=c["written"],is_plain_add=c["expected_plain"],carried_fusions=(),carried_read_fusions=(fused,),read=read,expected_sum=expected,pending=pending,update=update,**options)
        except (ValueError,RuntimeError,NotImplementedError):error=True
        def vals(value):
            if value is None:return None
            if isinstance(value,tuple):return [vals(v) for v in value]
            return value.data
        return dict(error=error,events=events,input=None if error else vals(result[0]),residual=None if error else vals(result[1]),gathered=gathered)
    default=dict(mode="read",empty=False,residual=True,plain=True,post=False,quant=False,read="norm",unary=False,
                 enters=False,move=False,gather=False,expected_plain=True,written=False,kind="partial",expected=0,
                 fused_read=False,accepts=False,fuse=False,bind=False,mutation=0,alias=False)
    cases=[]
    for m in range(11):cases.append(dict(default,mode="bind",mutation=m))
    for vals in itertools.product((False,True),repeat=7):
        cases.append(dict(default,mode="reduce",**dict(zip(("empty","plain","gather","fuse","fused_read","accepts","move"),vals))))
    for vals in itertools.product((False,True),repeat=6):
        for read in ("norm","quant","unfused"):
            cases.append(dict(default,**dict(zip(("empty","residual","plain","post","quant","unary"),vals)),read=read))
    for vals in itertools.product((False,True),repeat=7):
        cases.append(dict(default,mode="update",**dict(zip(("empty","residual","plain","enters","move","gather","post"),vals))))
    for kind,expected in itertools.product(("raw","partial","local","finalize","declared","custom","completed"),range(3)):
        for vals in itertools.product((False,True),repeat=6):
            cases.append(dict(default,mode="entry",kind=kind,expected=expected,**dict(zip(("empty","residual","plain","fuse","fused_read","bind"),vals))))
    for kind in ("raw","partial","local","finalize","declared","custom","completed"):
        for vals in itertools.product((False,True),repeat=4):
            cases.append(dict(default,mode="entry",kind=kind,plain=False,fuse=True,**dict(zip(("expected_plain","written","accepts","bind"),vals))))
    cases += [dict(c,alias=True) for c in cases if c["mode"]=="entry"]
    data="".join(json.dumps(c)+"\n" for c in cases)
    proc=subprocess.run([sys.argv[1]],input=data,text=True,capture_output=True,check=True)
    actual=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(actual)==len(cases),(len(actual),len(cases),proc.stderr)
    for i,(case,got) in enumerate(zip(cases,actual)):
        want=run(case)
        assert got==want,(i,case,got,want)
    print(f"PASS {len(cases)} T input read/completion cases")
    return 0
if __name__=="__main__":sys.exit(main())
