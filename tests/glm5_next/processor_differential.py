"""Native GLM processor against actual SGLang HF/position/hash implementations."""
import ast
from array import array
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, List, Tuple, Union
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN=SGLANG_COMMIT


def main():
    venv=os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve()!=Path(venv).resolve():
        os.execv(str(Path(venv)/"bin/python"),[str(Path(venv)/"bin/python"),*sys.argv])
    source=os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    model=os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_MODEL")
    if not source or not model or not Path(model,"processor_config.json").is_file():
        print("QVAC_GRID_TEST_SKIPPED: GLM checkpoint and pinned upstream required");return
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor
    assert transformers.__version__=="5.19.0"
    # The config, item and padding classes are imported from the checkout:
    # refuse a moving or locally modified tree instead of testing it.
    assert subprocess.check_output(["git","-C",source,"rev-parse","HEAD"],text=True).strip()==PIN
    subprocess.check_call(["git","-C",source,"diff","--quiet",PIN,"--","python/sglang"])
    torch.set_num_threads(8)
    def extract(path,names,namespace):
        raw=subprocess.check_output(["git","-C",source,"show",f"{PIN}:python/sglang/srt/{path}"])
        nodes=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert len(nodes)==len(names)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),path,"exec"),namespace)
    ns=dict(torch=torch,itertools=itertools,Any=Any,Union=Union,List=List,Tuple=Tuple)
    extract("layers/rotary_embedding/mrope_rope_index.py",["get_rope_index_glm4v"],ns)
    processor=AutoProcessor.from_pretrained(model,trust_remote_code=True)
    # Config registration comes from the checkout, not the installed HF default.
    sys.path.insert(0,str(Path(source)/"python"))
    from sglang.srt.configs.glm5_next import Glm5NextConfig
    from sglang.srt.managers.req_types import MultimodalDataItem
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.managers.mm_utils import pad_mm_tokens
    config=Glm5NextConfig.from_pretrained(model)
    device=sys.argv[3] if len(sys.argv)==4 and sys.argv[2]=="--device" else "cpu"
    proc=subprocess.Popen([sys.argv[1],model,*sys.argv[2:]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    count=0
    with tempfile.TemporaryDirectory(prefix="glm-processor-",dir=os.environ["TMPDIR"]) as directory:
        root=Path(directory);images=[]
        for i,(h,w) in enumerate([(112,112),(157,83),(85,229),(29,31),(56,56),(1,17),(225,223)]):
            y,x=np.indices((h,w));a=np.stack([(x*7+y*3+i)%256,(x*5+y*13)%256,(x*11+y*7+i)%256],axis=-1).astype(np.uint8)
            path=root/f"image-{i}.png";Image.fromarray(a).save(path);images.append((path,Image.open(path).convert("RGB")))
        cases=[([i],kwargs) for i in range(len(images)) for kwargs in [{},{"min_image_tokens":1,"max_image_tokens":4},
            {"min_image_tokens":4,"max_image_tokens":32},{"do_normalize":False},{"do_rescale":False}]]
        cases += [([0,1],{}),([1,0],{}),([0,0],{}),([0,1,2],{})]
        for indices,kwargs in cases:
            text="Start "+" middle ".join("<|begin_of_image|><|image|><|end_of_image|>" for _ in indices)+" end"
            ids=processor.tokenizer.encode(text);selected=[images[i][1] for i in indices]
            reference=processor(text=text,images=selected,return_tensors="pt",device=device,**kwargs)
            positions,delta=ns["get_rope_index_glm4v"](reference.input_ids,config,reference.image_grid_thw,None,reference.attention_mask)
            proc.stdin.write(json.dumps(dict(input_ids=ids,images=[str(images[i][0]) for i in indices],kwargs=kwargs))+"\n");proc.stdin.flush()
            actual=json.loads(proc.stdout.readline());assert "error" not in actual,(indices,kwargs,actual)
            assert actual["input_ids"]==reference.input_ids[0].tolist(),(indices,kwargs,"IDs")
            assert actual["positions"]==positions[:,0].flatten().tolist(),(indices,kwargs,"positions")
            assert actual["delta"]==delta.item(),(indices,kwargs,"delta")
            pixels=reference.pixel_values;offset=0;items=[]
            for i,grid in enumerate(reference.image_grid_thw.tolist()):
                size=int(np.prod(grid));value=pixels[offset:offset+size];offset+=size
                # GLM's default CPU feature transport hashes after transfer
                # (precompute_hash_before_cpu_transfer is false).
                item=MultimodalDataItem(modality=Modality.IMAGE,feature=value.cpu())
                item.model_specific_data["image_grid_thw"]=torch.tensor([grid],dtype=torch.int64)
                item.set_pad_value();native=actual["items"][i]
                assert native["grid"]==grid and native["shape"]==list(value.shape)
                assert native["sha256"]==hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),(indices,kwargs,"pixels",i)
                assert native["hash"]==item.hash and native["pad_values"]==list(item.pad_values),(indices,kwargs,"identity",i)
                item.offsets=[tuple(v) for v in native["offsets"]];items.append(item)
            padded=pad_mm_tokens(array("q",reference.input_ids[0].tolist()),SimpleNamespace(
                mm_items=items,im_token_id=config.image_token_id,audio_token_id=None,video_token_id=None))
            assert actual["padded_input_ids"]==list(padded)
            count+=1
        for kwargs in [{"max_image_tokens":0},{"patch_size":0}]:
            proc.stdin.write(json.dumps(dict(input_ids=[config.image_token_id],images=[str(images[0][0])],kwargs=kwargs))+"\n");proc.stdin.flush()
            assert "error" in json.loads(proc.stdout.readline());count+=1
    proc.stdin.close();assert proc.wait()==0
    print(f"PASS {count} GLM pixel/grid/ID/position/identity/error cases vs {PIN}")


if __name__=="__main__":main()
