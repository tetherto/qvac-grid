"""Trace comparison must reject different decode histories and missing logits."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
try:
    import torch
except ImportError:
    raise SystemExit(77)
script = Path(__file__).resolve().parents[2] / 'tools/upstream_reference/v41_trace/compare.py'
with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as scratch:
    root = Path(scratch)
    for side in ('native', 'upstream'):
        folder = root / side / 'rank0'; folder.mkdir(parents=True)
        entries = []
        for name, value in [('input_ids', torch.tensor([1457])), ('logits', torch.tensor([[1., 2.]]))]:
            filename = name + '.0.pt'; torch.save(value, folder / filename)
            entries.append(dict(name=name, call=0, shape=list(value.shape), file=filename))
        (folder/'index.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in entries))
    def run(*extra):
        return subprocess.run([sys.executable, str(script), str(root/'native'), str(root/'upstream'), *extra], capture_output=True, text=True)
    result = run(); assert result.returncode == 0, result.stderr
    assert all(x['equal'] for x in map(json.loads, result.stdout.splitlines()))
    result = run('--require-calls', '4')
    assert result.returncode != 0 and 'Incomplete forward-pass coverage' in result.stderr
    config = root/'config.json'
    config.write_text(json.dumps(dict(num_hidden_layers=2, kv_source_layer_ids=[], index_source_layer_ids=[])))
    result = run('--config', str(config))
    assert result.returncode != 0 and 'Missing required boundaries' in result.stderr
    torch.save(torch.tensor([[float('nan'), 2.]]), root/'native/rank0/logits.0.pt')
    result = run(); assert result.returncode != 0 and 'Nonfinite tensor' in result.stderr
    torch.save(torch.tensor([[1., 2.]]), root/'native/rank0/logits.0.pt')
    for side, value in [('native', 2**40+1), ('upstream', 2**40)]:
        folder=root/side/'rank0'
        torch.save(torch.tensor([value]), folder/'selection.0.pt')
        with (folder/'index.jsonl').open('a') as f:
            f.write(json.dumps(dict(name='selection',call=0,shape=[1],file='selection.0.pt'))+'\n')
    result=run(); assert result.returncode==0, result.stderr
    selected=next(x for x in map(json.loads,result.stdout.splitlines()) if x['name']=='selection')
    assert selected['outside_envelope']==1.0
    torch.save(torch.tensor([2**40]), root/'native/rank0/selection.0.pt')
    # An SGLang trace can read a boundary twice inside one forward; align by the
    # input_ids marker, not by each tensor name's invocation count.
    folder=root/'upstream/rank0'
    torch.save(torch.tensor([[1., 2.]]),folder/'logits.extra.pt')
    with (folder/'index.jsonl').open('a') as f:
        f.write(json.dumps(dict(name='logits',call=1,shape=[1,2],file='logits.extra.pt'))+'\n')
    result=run(); assert result.returncode==0 and all(x['equal'] for x in map(json.loads,result.stdout.splitlines()))
    torch.save(torch.tensor([14]), root/'native/rank0/input_ids.0.pt')
    result = run(); assert result.returncode != 0 and 'Input IDs differ' in result.stderr
    torch.save(torch.tensor([1457]), root/'native/rank0/input_ids.0.pt')
    index = root/'upstream/rank0/index.jsonl'
    index.write_text(index.read_text().splitlines()[0]+'\n')
    result = run(); assert result.returncode != 0 and 'No paired logits' in result.stderr
print('trace comparison: history, logits, coverage, and nonfinite checks pass')
