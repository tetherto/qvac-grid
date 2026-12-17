#!/usr/bin/env python3
"""Convert actual pinned TP4 vision tapes to native checkpoint fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import save_file


def main():
    p=argparse.ArgumentParser();p.add_argument("capture",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--min-images",type=int,default=1)
    a=p.parse_args();manifest={}
    for rank in sorted(a.capture.glob("rank-*")):
        tensors={};sources=[]
        for tape in sorted(rank.glob("forward-*.pt")):
            batch=torch.load(tape,map_location="cpu",weights_only=True)
            if batch["grid"].size(0)<a.min_images:continue
            i=len(sources)
            for name,value in batch.items():tensors[f"case{i}.{name}"]=value.contiguous().clone()
            sources.append({"file":str(tape),"sha256":hashlib.sha256(tape.read_bytes()).hexdigest(),
                "grid":batch["grid"].tolist(),"output_shape":list(batch["output"].shape)})
        if not sources:raise RuntimeError("empty pinned vision rank tape")
        root=a.output/rank.name;root.mkdir(parents=True,exist_ok=True)
        save_file(tensors,root/"model.safetensors")
        (root/"model.safetensors.index.json").write_text(json.dumps({
            "metadata":{"total_size":sum(t.numel()*t.element_size() for t in tensors.values())},
            "weight_map":{name:"model.safetensors" for name in tensors}},indent=2)+"\n")
        manifest[rank.name]={"cases":sources,"sha256":hashlib.sha256((root/"model.safetensors").read_bytes()).hexdigest()}
    if not manifest:raise RuntimeError("no captured vision ranks")
    (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"converted {len(manifest)} ranks, {sum(len(v['cases']) for v in manifest.values())} vision cases")


if __name__=="__main__":main()
