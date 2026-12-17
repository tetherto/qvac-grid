#!/usr/bin/env python3
"""Compare eager and breakable target/MTP prefill over changing live layouts.

Every wave (cold, cached, cold) of the breakable run must equal the eager run.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integration'))
from http_server_integration import running_server, json_request, request


def main():
    p = argparse.ArgumentParser()
    p.add_argument('server'); p.add_argument('model'); p.add_argument('artifacts')
    p.add_argument('mode', choices=['plain', 'nextn'])
    p.add_argument('--eager-symm', action='store_true',
                   help='regress single-row packed extend with prefill graphs off')
    a = p.parse_args()
    if not Path(a.model).is_dir():
        print('QVAC_GRID_TEST_SKIPPED: Qwen checkpoint missing')
        return
    config = json.loads((Path(a.model) / 'config.json').read_text())
    vocab = config.get('text_config', config)['vocab_size']
    args = SimpleNamespace(**vars(a), devices=os.environ.get('CUDA_VISIBLE_DEVICES', '0,1'),
        tp_size=2, ep_size=2, context_length=8192, max_total_tokens=16384,
        max_prefill_tokens=4096, startup_timeout=1800)
    os.environ['QVAC_GRID_PREFILL_GRAPH_TRACE'] = '1'
    flags = ['--enable-deterministic-inference', '--chunked-prefill-size', '256',
             '--max-running-requests', '8', '--max-mamba-cache-size', '48',
             '--cuda-graph-batch-sizes', '1,2,4,8', '--random-seed', '1234',
             '--prefill-decode-interval', '0', '--attention-backend', 'fa3']
    if a.mode == 'nextn':
        flags += ['--speculative-algorithm', 'NEXTN', '--speculative-num-steps', '3',
                  '--speculative-eagle-topk', '1', '--speculative-num-draft-tokens', '4']
    def ids(n, offset=0):
        return [(32 + (i + offset) % 97) % vocab for i in range(n)]
    inputs = [ids(n) for n in [1, 3, 63, 65, 127, 129, 255, 257, 513]]
    inputs += [[ids(63), ids(257, 1), ids(513, 2)]]
    expected = None
    if a.eager_symm:
        # Deterministic repeat checks; active collective parity is gated separately.
        flags += ['--enable-torch-symm-mem']
    for graphs in ([False] if a.eager_symm else [False, True]):
        extra = flags + ([] if graphs else ['--disable-prefill-cuda-graph'])
        with running_server(args, *extra) as (_, port, log):
            results = []
            # First wave cold, second cached (different live prefix lengths),
            # third cold again. Reuse the same graph buckets with new metadata.
            for repeat in range(3):
                if repeat != 1:
                    status, _, reply = request(port, 'POST', '/flush_cache?timeout=60')
                    assert status == 200 and b'Cache flushed.' in reply, reply
                wave = []
                for tokens in inputs:
                    status, reply = json_request(port, 'POST', '/generate', dict(
                        input_ids=tokens, sampling_params=dict(temperature=0,
                            max_new_tokens=16, ignore_eos=True)), timeout=600)
                    assert status == 200, reply
                    rows = reply if isinstance(reply, list) else [reply]
                    assert all(len(row['output_ids']) == 16 for row in rows), reply
                    wave.append([row['output_ids'] for row in rows])
                results.append(wave)
            # Cold waves repeat exactly. The cached wave may differ from cold,
            # including a whole row, in eager and breakable modes alike, so
            # only their parity is checked below.
            assert results[0] == results[2], 'cold repeat instability'
            if expected is None:
                expected = results
            else:
                assert results == expected, 'breakable prefill differs from eager'
            trace = log.read_text()
            assert ('prefill_graph target tokens=' in trace) == graphs
            if a.mode == 'nextn':
                assert ('prefill_graph draft tokens=' in trace) == graphs
            print(json.dumps(dict(mode=a.mode, graphs=graphs, requests=36, log=str(log))))
    print('changing_bucket_live_layout_and_cache_parity=true')


if __name__ == '__main__':
    main()
