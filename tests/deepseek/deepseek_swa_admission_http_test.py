"""SWA pressure must queue prefills safely and retry when windows are freed.

Use normal-text tokenized prompts supplied by QVAC_GRID_TEST_SWA_CORPUS.
Server: TP4, context >= 9216, FULL 262144, SWA ratio .1, running limit >= 8,
chunked prefill 8192, cache disabled, graph buckets 1,2,4,8. No request may
wait for another request to finish once decode has released SWA capacity.
"""
import concurrent.futures
import json
import os
import threading
import time
import urllib.request
from pathlib import Path

url = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL')
corpus = os.environ.get('QVAC_GRID_TEST_SWA_CORPUS')
if not url or not corpus or not Path(corpus).is_file():
    print('QVAC_GRID_TEST_SKIPPED: set server URL and QVAC_GRID_TEST_SWA_CORPUS')
    raise SystemExit(0)
prompts = json.loads(Path(corpus).read_text())
assert len(prompts) >= 8 and all(len(p['input_ids']) >= 8192 for p in prompts[:8])
for count in (4, 8):
    barrier = threading.Barrier(count)
    def request(index):
        payload = dict(input_ids=prompts[index]['input_ids'][:8192], stream=True,
                       sampling_params=dict(temperature=0, max_new_tokens=1000,
                                            ignore_eos=True))
        body = urllib.request.Request(url.rstrip('/')+'/generate',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        barrier.wait()
        first = None
        ids = []
        with urllib.request.urlopen(body, timeout=600) as response:
            for line in response:
                if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
                    continue
                row = json.loads(line[5:])
                if 'error' in row:
                    raise AssertionError(row)
                ids = row.get('output_ids', ids)
                if ids and first is None:
                    first = time.monotonic()
        finished = time.monotonic()
        assert first is not None and len(ids) == 1000, (first, len(ids))
        return first, finished
    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        rows = list(pool.map(request, range(count)))
    assert max(first for first, _ in rows) < min(end for _, end in rows), (
        'A queued prefill waited for request completion despite window eviction', rows)
    print(f'passed SWA pressure concurrency={count}', flush=True)
