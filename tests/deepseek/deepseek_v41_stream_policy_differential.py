"""CPU comparison with actual SGLang mhc.use_stats_stream, selected SM90 policy.

Native deviation (V4.1 verify-size mHC stats stream): target-verify
batches up to the package's target_verify_max_rows take the non-SM90 rule
(every verify batch overlaps); every other case keeps the SM90 rule. With
"blackwell" after the policy, every case takes the non-SM90 rule."""
import ast
import __future__
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

root=Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE",""))
if not (root/"python").is_dir():raise SystemExit(77)
policy=json.loads(Path(sys.argv[2]).read_text())
pin=policy["upstream_commit"]
path=policy["source"]
raw=subprocess.check_output(["git","-C",str(root),"show",pin+":"+path])
assert policy["source_sha256"]==hashlib.sha256(raw).hexdigest()
function=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=="use_stats_stream")
platform=SimpleNamespace(is_sm90=True)
namespace={"get_platform":lambda:platform}
exec(compile(ast.Module(body=[function],type_ignores=[]),path,"exec",flags=__future__.annotations.compiler_flag),namespace)
verify_limit=policy["target_verify_max_rows"]
blackwell=sys.argv[3:]==["blackwell"]
rows=[];expected=[]
for enabled in [False,True]:
 for mode in ["decode","verify","extend","idle","draft"]:
  for count in [0,1,2,4,8,16,32,63,64,65,96,128,256,384,512,513,1024]:
   # An empty forward returns before the HC stats; only Blackwell's rule
   # would answer for it.
   if blackwell and count==0:continue
   m=SimpleNamespace(is_decode=lambda v=mode:v=="decode",is_target_verify=lambda v=mode:v=="verify")
   platform.is_sm90=not blackwell and not (mode=="verify" and count<=verify_limit)
   value=namespace["use_stats_stream"](SimpleNamespace(pre_from_prev=enabled),SimpleNamespace(forward_mode=m),SimpleNamespace(shape=(count,)))
   rows.append((int(enabled),mode,count));expected.append(int(value))
payload="".join(f"{enabled} {mode} {count}\n" for enabled,mode,count in rows)
actual=list(map(int,subprocess.check_output([sys.argv[1],sys.argv[2],"--probe"],input=payload,text=True).splitlines()))
assert actual==expected,next((r,a,b) for r,a,b in zip(rows,actual,expected) if a!=b)
print(f"PASS {len(rows)} exact pinned HC stream eligibility cases")
