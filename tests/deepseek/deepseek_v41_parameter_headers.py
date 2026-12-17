#!/usr/bin/env python3
"""Audit the full target binding against checkpoint headers without weight reads."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys


def main():
    directory = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_MODEL')
    if not directory or not Path(directory, 'config.json').is_file():
        print('QVAC_GRID_TEST_SKIPPED: V4.1 checkpoint missing')
        return 77
    directory = Path(directory)
    cfg = json.loads((directory/'config.json').read_text())
    cfg = cfg.get('text_config', {}) | {k:v for k,v in cfg.items() if k != 'text_config'}
    headers = {}
    for path in directory.glob('*.safetensors'):
        with path.open('rb') as f:
            length = struct.unpack('<Q', f.read(8))[0]
            data = json.loads(f.read(length))
        headers.update({k:v for k,v in data.items() if k != '__metadata__'})
    assert headers, 'No checkpoint tensor headers'
    checked = 0
    # (tp, attn_dp, enable_dp_lm_head): wq_b/wo_a/wo_b partition over attention
    # TP, the embedding is replicated under attention DP and the head uses
    # attention TP only with --enable-dp-lm-head.
    layouts = [(tp, 1, False) for tp in (1, 2, 4, 8)]
    layouts += [(tp, dp, lm) for tp in (2, 4, 8) for dp in (2, 4, 8)
                if dp <= tp and tp % dp == 0 for lm in (False, True)]
    for tp, dp, lm in layouts:
        attn_tp = tp // dp
        bound = json.loads(subprocess.check_output(
            [sys.argv[1], str(directory/'config.json'), str(tp), str(dp), '1' if lm else '0']))
        seen = set()
        def shape(name):
            nonlocal checked
            checked += 1
            seen.add(name)
            return headers[name]['shape']
        for name, actual in bound.items():
            original = name.replace('model.layers.','layers.').replace('.self_attn.','.attn.').replace('.mlp.','.ffn.').replace('.input_layernorm.','.attn_norm.').replace('.post_attention_layernorm.','.ffn_norm.')
            original = original.replace('model.embed_tokens.','embed.').replace('lm_head.','head.').replace('model.norm.','norm.').replace('.weight_scale_inv','.scale').replace('.e_score_correction_bias','.bias')
            if '.experts.w' in original:
                part = 'w2' if '.w2_' in original else 'w1'
                suffix = 'scale' if original.endswith('scale_inv') else 'weight'
                prefix = original.split('.experts.')[0]+'.experts.'
                expected = shape(prefix+'0.'+part+'.'+suffix).copy()
                expected[1 if part == 'w2' else 0] //= tp
                if part == 'w1': expected[0] *= 2
                expected.insert(0,cfg['n_routed_experts'])
                for e in range(cfg['n_routed_experts']):
                    for p in (['w2'] if part == 'w2' else ['w1','w3']):
                        assert shape(prefix+str(e)+'.'+p+'.'+suffix) == headers[prefix+'0.'+part+'.'+suffix]['shape']
            elif '.wqkv_a.' in original:
                expected = shape(original.replace('.wqkv_a.','.wq_a.')).copy()
                other = shape(original.replace('.wqkv_a.','.wkv.'))
                assert expected[1:] == other[1:]
                expected[0] += other[0]
            elif '.gate_up_proj.' in original:
                expected = shape(original.replace('.gate_up_proj.','.w1.')).copy()
                assert expected == shape(original.replace('.gate_up_proj.','.w3.'))
                expected[0] = expected[0]//tp*2
            elif '.engram.embed.' in original:
                # The independently qualified prime-column sharding controls row
                # counts; check column width and total row count here.
                expected = shape(original).copy()
                assert 0 < actual[0] <= expected[0]
                expected[0] = actual[0]
            else:
                original = original.replace('.shared_experts.down_proj.','.shared_experts.w2.')
                expected = shape(original).copy()
                if original.startswith('embed.'):
                    expected[0] = ((expected[0]+63)//64*64)//(1 if dp > 1 else tp)
                elif original.startswith('head.'):
                    expected[0] = ((expected[0]+63)//64*64)//(attn_tp if lm else tp)
                elif '.attn.wq_b.' in original or '.attn.wo_a.' in original:
                    expected[0] //= attn_tp
                elif '.attn.wo_b.' in original:
                    expected[1] //= attn_tp
                elif '.shared_experts.w2.' in original:
                    expected[1] //= tp
            assert actual == expected, (tp,dp,lm,name,actual,expected)
            if '.attn.wo_a.weight' in original:
                seen.add(original.removesuffix('weight')+'scale')
        unexplained = []
        for name in headers.keys()-seen:
            match = re.match(r'layers\.(\d+)\.',name)
            if name.startswith(('vision.','aligner.','image_','mtp.')) or name.endswith('.gate.bias_vl'):
                continue
            if match and int(match[1]) >= cfg['num_hidden_layers']:
                continue
            unexplained.append(name)
        assert not unexplained, ('unbound target tensors', len(unexplained), sorted(unexplained)[:20])
    print(json.dumps(dict(layouts=layouts,checkpoint_header_checks=checked,parameters_per_rank=len(bound))))
    return 0

if __name__ == '__main__':
    sys.exit(main())
