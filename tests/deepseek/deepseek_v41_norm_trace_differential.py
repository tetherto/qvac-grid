"""Replay every captured Q norm independently, without native chaining."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    required = ['QVAC_GRID_TEST_V41_TRACE', 'QVAC_GRID_TEST_V41_CHECKPOINT',
                'QVAC_GRID_TEST_DEEPSEEK_PACKAGE', 'QVAC_GRID_TEST_UPSTREAM_VENV']
    if any(not os.environ.get(key) for key in required):
        return 77
    trace, checkpoint, package, venv = [Path(os.environ[key]) for key in required]
    if not all(p.is_dir() for p in (trace, checkpoint, package, venv)):
        return 77
    if Path(sys.prefix).resolve() != venv.resolve():
        return subprocess.run([str(venv/'bin/python'), *sys.argv]).returncode
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    config = json.loads((checkpoint/'config.json').read_text())
    config = {**config.get('text_config', {}), **config}
    index = json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    calls = sorted({json.loads(line)['call'] for line in (trace/'index.jsonl').read_text().splitlines()
                    if json.loads(line)['name'] == 'input_ids'})
    if not calls or calls[0] != 0:
        raise ValueError('missing prefill capture')
    tensors, cases = {}, []
    for layer in range(config['num_hidden_layers']):
        key = f'layers.{layer}.attn.q_norm.weight'
        with safe_open(str(checkpoint/index[key]), framework='pt') as f:
            weight = f.get_tensor(key)
        for call in calls:
            name = f'layer{layer}.call{call}'
            prefix = f'model.layers.{layer}.self_attn'
            tensors[name+'.qkv'] = torch.load(trace/f'{prefix}.wqkv_a.{call}.pt', weights_only=True)
            tensors[name+'.expected'] = torch.load(trace/f'{prefix}.q_norm.{call}.pt', weights_only=True)
            tensors[name+'.weight'] = weight.clone()
            cases.append(f"{name} {config['rms_norm_eps']}\n")
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        root = Path(directory)
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(root/'tensors.safetensors'))
        (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k: 'tensors.safetensors' for k in tensors}}))
        (root/'cases.txt').write_text(''.join(cases))
        return subprocess.run([sys.argv[1], directory, str(package/'manifest.json'), str(package)]).returncode


if __name__ == '__main__':
    sys.exit(main())
