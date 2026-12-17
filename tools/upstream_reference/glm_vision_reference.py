#!/usr/bin/env python3
"""Freeze actual GLM image/processor bytes; collect pinned TP4 image serving.

Development only. Generated artifacts must stay in a remote evidence directory.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def request(port, path, value=None):
    req=urllib.request.Request(f"http://127.0.0.1:{port}{path}",
        data=None if value is None else json.dumps(value).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=300) as response:return json.load(response)


def freeze(a):
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor
    assert transformers.__version__ == "5.19.0"
    assert subprocess.check_output(["git","-C",str(a.upstream),"rev-parse","HEAD"],text=True).strip()==PIN
    sys.path.insert(0,str(a.upstream/"python"))
    from sglang.srt.layers.rotary_embedding.mrope_rope_index import get_rope_index_glm4v
    from sglang.srt.configs.glm5_next import Glm5NextConfig
    processor=AutoProcessor.from_pretrained(a.model,trust_remote_code=True)
    config=Glm5NextConfig.from_pretrained(a.model)
    media=a.output/"media";media.mkdir(exist_ok=True)
    images=[]
    image_specs=[("square",112,112,7),("portrait",157,83,13),("landscape",85,229,19),("odd",29,31,23)]
    if getattr(a,"large_images",False):image_specs.append(("large",896,896,29))
    for name,h,w,seed in image_specs:
        y,x=np.indices((h,w))
        pixels=np.stack([(x*seed+y*3)%256,(x*5+y*seed)%256,(x*11+y*7+seed)%256],axis=-1).astype(np.uint8)
        path=media/f"{name}.png";Image.fromarray(pixels).save(path)
        images.append((name,path,Image.open(path).convert("RGB")))
    cases=[(name,[i],{}) for i,(name,_,_) in enumerate(images)]
    cases += [("multiple",[0,1],{}),("reverse",[1,0],{}),("repeat",[0,0],{}),
        ("budget",[2],{"max_image_tokens":32}),("small_budget",[3],{"min_image_tokens":1,"max_image_tokens":4})]
    if getattr(a,"large_images",False):cases.append(("cross_chunk",[4],{}))
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    result={"pin":PIN,"transformers":transformers.__version__,"model":str(a.model),
        "config":{n:digest(a.model/n) for n in ["config.json","processor_config.json","model.safetensors.index.json"]},
        "media":{n:{"file":str(p),"sha256":digest(p),"size":list(im.size)} for n,p,im in images},"cases":[]}
    for name,indices,kwargs in cases:
        selected=[images[i][2] for i in indices]
        text="Compare these images: "+" and ".join("<|begin_of_image|><|image|><|end_of_image|>" for _ in selected)+" Describe the colors briefly."
        if name=="cross_chunk":text += " Describe the colors and explain the repeating spatial pattern." * 180
        batch=processor(text=text,images=selected,return_tensors="pt",**kwargs)
        positions,delta=get_rope_index_glm4v(batch.input_ids,config,batch.image_grid_thw,None,batch.attention_mask)
        torch.save(dict(batch,positions=positions,position_delta=delta),a.output/f"processor-{name}.pt")
        result["cases"].append({"name":name,"images":[images[i][0] for i in indices],"text":text,"kwargs":kwargs,
            "input_ids":batch.input_ids.tolist(),"grid":batch.image_grid_thw.tolist(),
            "pixels_sha256":hashlib.sha256(batch.pixel_values.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
            "positions_sha256":hashlib.sha256(positions.contiguous().numpy().tobytes()).hexdigest(),"delta":delta.tolist()})
    (a.output/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"frozen {len(cases)} processor cases",flush=True)
    return result


def serve(a,m):
    spec=importlib.util.spec_from_file_location("glm_reference_gate",a.gate/"gate.py")
    gate=importlib.util.module_from_spec(spec);sys.modules[spec.name]=gate;spec.loader.exec_module(gate)
    with gate.claim(Path.home()/"gpu-claims.txt",[],"codex-glmv-images-any:4",pick=4) as verify:
        gpus=verify.gpus
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(map(str,gpus)),PYTHONPATH=str(a.upstream/"python"),
            TMPDIR=str(a.output/"scratch"),XDG_CACHE_HOME=str(a.output/"cache"),HF_HOME=str(a.output/"cache/hf"),
            TRITON_CACHE_DIR=str(a.output/"cache/triton"),TORCH_EXTENSIONS_DIR=str(a.output/"cache/torch"),
            FLASHINFER_WORKSPACE_BASE=str(a.output/"cache/flashinfer"),DG_JIT_CACHE_DIR=str(a.output/"cache/deep-gemm"),OMP_NUM_THREADS="8",MAX_JOBS="3")
        if a.capture_components:
            site=a.output/"capture-site";site.mkdir(exist_ok=True)
            (site/"sitecustomize.py").write_text(CAPTURE_SITE)
            env["PYTHONPATH"]=str(site)+":"+env["PYTHONPATH"]
            env["GLM_VISION_REFERENCE_CAPTURE"]=str(a.output/"components")
        cuda=str(a.cuda_home)
        env["CUDA_HOME"]=env["CUDA_PATH"]=cuda;env["PATH"]=cuda+"/bin:"+env["PATH"]
        command=["taskset","-c",gate.gpu_cpus(gpus,(a.server_cpu_base,a.server_cpu_base+63)),sys.executable,"-m","sglang.launch_server",
            "--model-path",str(a.model),"--host","127.0.0.1","--port",str(a.port),"--tp-size","4","--trust-remote-code",
            "--context-length","8192","--max-total-tokens","16384","--max-running-requests","8","--max-mamba-cache-size","48",
            "--chunked-prefill-size","2048","--mem-fraction-static","0.80","--moe-runner-backend","marlin",
            "--random-seed","1234","--cuda-graph-max-bs-decode","8","--cuda-graph-bs-decode","1","2","4","8"]
        provenance={k:v for k,v in env.items() if k not in os.environ or os.environ[k]!=v}
        (a.output/"command.json").write_text(json.dumps({"command":command,"gpus":gpus,"environment":provenance},indent=2)+"\n")
        with (a.output/"server.log").open("w") as log:
            child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            print(f"server PID {child.pid}; GPUs {gpus}",flush=True)
            try:
                deadline=time.monotonic()+3600
                while True:
                    if child.poll() is not None:raise RuntimeError(f"upstream exited {child.returncode}")
                    try:info=request(a.port,"/get_server_info");break
                    except Exception:
                        if time.monotonic()>deadline:raise
                        time.sleep(5)
                (a.output/"server-info.json").write_text(json.dumps(info,indent=2)+"\n")
                results=[]
                for case in m["cases"]:
                    data=["data:image/png;base64,"+base64.b64encode(Path(m["media"][n]["file"]).read_bytes()).decode() for n in case["images"]]
                    payload={"text":case["text"],"image_data":data,"sampling_params":{"temperature":0,"max_new_tokens":16},"return_logprob":True,"top_logprobs_num":3}
                    if case["kwargs"]:payload["mm_processor_kwargs"]={"images_kwargs":case["kwargs"]}
                    start=time.monotonic();response=request(a.port,"/generate",payload)
                    results.append({"case":case["name"],"request":payload,"seconds":time.monotonic()-start,"response":response})
                    (a.output/"serving.json").write_text(json.dumps(results,indent=2)+"\n")
                    print("served "+case["name"],flush=True)
                image_payload=results[0]["request"]
                text_payload={"text":"Give one primary color.","sampling_params":{"temperature":0,"max_new_tokens":16}}
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures=[pool.submit(request,a.port,"/generate",payload) for payload in [text_payload,image_payload]]
                    results.append({"case":"mixed-text-image","responses":[future.result() for future in futures]})
                (a.output/"serving.json").write_text(json.dumps(results,indent=2)+"\n")
                print("upstream image reference complete",flush=True)
            finally:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=60)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()


# Inject hooks without modifying the immutable pin or adding a serving path.
# These runs are component evidence; their timings are not performance data.
CAPTURE_SITE=r'''
import os
if os.environ.get("GLM_VISION_REFERENCE_CAPTURE"):
    import torch
    from pathlib import Path
    from sglang.srt.models.glm5_next import Glm5NextVisionModel
    original=Glm5NextVisionModel.__init__
    def init(self,*args,**kwargs):
        original(self,*args,**kwargs)
        self._reference_sequence=0
        self._reference_tape={}
        def start(module,inputs,kw):
            module._reference_tape={"pixels":inputs[0].detach().cpu(),"grid":kw["grid_thw"].detach().cpu()}
        self.register_forward_pre_hook(start,with_kwargs=True)
        for name,module in self.named_modules():
            if name in ("patch_embed","post_layernorm","downsample","merger") or (name.startswith("blocks.") and name.count(".")==1):
                def record(module,inputs,output,key=name):
                    self._reference_tape[key]=output.detach().cpu()
                module.register_forward_hook(record)
        def finish(module,inputs,output):
            module._reference_tape["output"]=output.detach().cpu()
            rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else torch.cuda.current_device()
            root=Path(os.environ["GLM_VISION_REFERENCE_CAPTURE"])/f"rank-{rank}"
            root.mkdir(parents=True,exist_ok=True)
            torch.save(module._reference_tape,root/f"forward-{module._reference_sequence:04d}.pt")
            module._reference_sequence+=1;module._reference_tape={}
        self.register_forward_hook(finish)
    Glm5NextVisionModel.__init__=init
'''


def main():
    p=argparse.ArgumentParser();p.add_argument("--model",type=Path,required=True);p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--gate",type=Path,default=Path.home()/"gate")
    p.add_argument("--port",type=int,default=32491);p.add_argument("--processor-only",action="store_true")
    p.add_argument("--capture-components",action="store_true")
    p.add_argument("--large-images",action="store_true",help="Include large and cross-chunk image gate fixtures")
    p.add_argument("--server-cpu-base",type=int,default=64)
    p.add_argument("--cuda-home",type=Path,default=os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"),
        help="CUDA toolkit location; defaults to CUDA_HOME or CUDA_PATH")
    a=p.parse_args()
    if not a.processor_only and not a.cuda_home:p.error("--cuda-home (or CUDA_HOME/CUDA_PATH) is required for serving")
    a.output.mkdir(parents=True,exist_ok=True)
    for n in ["scratch","cache"]:(a.output/n).mkdir(exist_ok=True)
    os.environ["TMPDIR"]=str(a.output/"scratch")
    os.environ["HF_HOME"]=str(a.output/"cache/hf")
    os.environ["XDG_CACHE_HOME"]=str(a.output/"cache")
    m=freeze(a)
    if not a.processor_only:serve(a,m)


if __name__=="__main__":main()
