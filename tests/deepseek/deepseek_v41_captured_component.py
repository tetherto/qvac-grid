"""Optional real-capture CTest entry point; missing external fixtures skip."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    keys=('QVAC_GRID_TEST_V41_TRACE','QVAC_GRID_TEST_V41_CHECKPOINT',
          'QVAC_GRID_TEST_DEEPSEEK_PACKAGE','QVAC_GRID_TEST_UPSTREAM_VENV')
    if any(not os.environ.get(k) for k in keys):
        return 77
    trace,checkpoint,package,venv=(Path(os.environ[k]) for k in keys)
    if not all(p.is_dir() for p in (trace,checkpoint,package,venv)):
        return 77
    if not (trace/'index.jsonl').is_file():
        return 77
    mode,executable=sys.argv[1:]
    if mode=='flash' and not (trace/'flash.jsonl').is_file():
        return 77
    if mode=='marlin' and not (trace/'model.layers.0.mlp.experts.marlin.x.0.pt').is_file():
        return 77
    if mode=='linears' and not (trace/'model.layers.0.self_attn.wqkv_a.input.0.pt').is_file():
        return 77
    root=Path(__file__).resolve().parents[2]
    graphs=mode=='attention' and os.environ.get('QVAC_GRID_TEST_V41_ATTENTION_GRAPHS')=='1'
    if graphs and not (trace/'input_ids.1.pt').is_file():
        return 77
    suffix='-graphs' if graphs else ''
    command=[str(venv/'bin/python'),str(root/f'tools/upstream_reference/v41_trace/replay_{mode}.py'),
             '--trace',str(trace),'--checkpoint',str(checkpoint),'--package',str(package),
             '--executable',executable,'--output',str(Path(os.environ['TMPDIR'])/f'v41-{mode}{suffix}-results.json')]
    if graphs:
        command+=['--graphs']
        if context:=os.environ.get('QVAC_GRID_TEST_V41_ATTENTION_GRAPH_CONTEXT'):
            command+=['--graph-context',context]
    if mode in ('marlin','linears','projection','attention'):
        tp=os.environ.get('QVAC_GRID_TEST_V41_TRACE_TP')
        if not tp:
            return 77
        command+=['--tp',tp]
    return subprocess.run(command).returncode


if __name__=='__main__':
    sys.exit(main())
