"""CPU comparison against actual pinned draft capture and backend gates.

With "blackwell" after the policy, the capture limit is Blackwell's."""
import ast
import __future__
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

root=Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE",""))
if not (root/"python").is_dir():raise SystemExit(77)
policy=json.loads(Path(sys.argv[2]).read_text())
pin=policy["upstream_commit"]
path=policy["source"]
raw=subprocess.check_output(["git","-C",str(root),"show",pin+":"+path])
assert hashlib.sha256(raw).hexdigest()==policy["source_sha256"]
tree=ast.parse(raw)
attention=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="DSparkAttention")
def assignment(nodes,name):
    return next(x.value for x in ast.walk(nodes) if isinstance(x,ast.Assign)
                and any((isinstance(t,ast.Attribute) and t.attr==name)
                        or (isinstance(t,ast.Name) and t.id==name) for t in x.targets))
def evaluate(node,namespace):return eval(compile(ast.Expression(node),path,"eval"),namespace)
blackwell=sys.argv[3:]==["blackwell"]
limit=evaluate(assignment(attention,"_multi_stream_bs_limit"),{"get_platform":lambda:NS(is_blackwell=blackwell)})
assert limit==policy["capture_max_rows"]
expression=assignment(attention,"enable_multi_stream")
rows=[];expected=[]
for selected in [False,True]:
    for capture in [False,True]:
        for count in [0,1,2,6,12,48,63,64,65,96,128,256]:
            value=evaluate(expression,{"self":NS(alt_streams=[] if selected else None,_multi_stream_bs_limit=limit),
                "get_is_capture_mode":lambda v=capture:v,"hidden_states":NS(shape=(count,))})
            rows.append((int(selected),int(capture),count));expected.append(int(value))
actual=list(map(int,subprocess.check_output([sys.argv[1],sys.argv[2],"--probe"],
    input="".join(f"{s} {c} {n}\n" for s,c,n in rows),text=True).splitlines()))
assert actual==expected
# The draft constructor deliberately binds HC only on Blackwell. Inspect its
# actual condition without initializing a GPU or claiming deferred hardware.
draft=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="DeepseekV4ForCausalLMDSpark")
hc=assignment(draft,"hc_stats_stream").test
for blackwell in [False,True]:
    enabled=evaluate(hc,{"use_multi_stream":True,"torch":NS(version=NS(cuda="enabled")),
        "config":NS(hc_pre_from_prev_sublayer=True),"get_platform":lambda v=blackwell:NS(is_blackwell=v)})
    assert bool(enabled)==blackwell
# Even though its stream exists, routed MXFP8 prequant rejects the selected
# H100 Marlin runner before accessing quant-method/dispatcher-specific state.
v2="python/sglang/srt/models/deepseek_v2.py"
source=subprocess.check_output(["git","-C",str(root),"show",pin+":"+v2])
method=next(x for x in ast.walk(ast.parse(source)) if isinstance(x,ast.FunctionDef)
            and x.name=="_compute_routed_mxfp8_prequant_enabled")
method.body=[x for x in method.body if not isinstance(x,(ast.Import,ast.ImportFrom))]
namespace={"_is_cuda":True,"get_moe_runner_backend":lambda:NS(is_flashinfer_mxfp4=lambda:False)}
exec(compile(ast.Module(body=[method],type_ignores=[]),v2,"exec",flags=__future__.annotations.compiler_flag),namespace)
enabled,reason=namespace[method.name](NS(routed_quant_stream=object(),_enable_a2a_moe=False,_fuse_shared_experts_inside_sbo=False))
assert not enabled and reason=="MoE runner backend not flashinfer_mxfp4"
envpath="python/sglang/srt/environ.py"
environment=ast.parse(subprocess.check_output(["git","-C",str(root),"show",pin+":"+envpath]))
for name in ["SGLANG_DSPARK_ENABLE_MULTI_STREAM","SGLANG_OPT_USE_MULTI_STREAM_OVERLAP"]:
    declaration=assignment(environment,name)
    assert isinstance(declaration,ast.Call) and declaration.func.id=="EnvBool"
    assert declaration.args[0].value is True
print(f"PASS {len(rows)} exact draft Q/KV capture cases; pinned HC platform and Marlin prequant refusals")
