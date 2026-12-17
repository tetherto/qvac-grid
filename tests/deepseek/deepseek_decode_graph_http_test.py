"""Live regression: a request batch above the CUDA graph capture ceiling stays valid.

Run against both --cuda-graph-batch-sizes 1,2,4,8 and
--disable-cuda-graph, with --max-running-requests at least 9. Repeat with DSpark enabled to check its host output buffers too.
No synthetic token IDs are sent.
"""
import json
import os
import sys
from pathlib import Path
import urllib.request

url = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL')
if not url:
    print('QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL')
    raise SystemExit(77)
prompts = [
    'Explain how a library organizes books for readers.',
    'Describe three practical ways to conserve water at home.',
    'Explain how a bicycle changes direction when turning.',
    'Describe the difference between weather and climate.',
    'Explain why clear instructions are useful when learning to cook.',
    'Describe how a team can review a software change effectively.',
    'Explain why software tests include both normal cases and edge cases.',
    'Describe how a garden changes during the seasons.',
    'Explain how a train timetable helps people plan a journey.',
]
def check_wave(count, temperature, top_k, background=""):
    texts = [background + prompt for prompt in prompts[:count]]
    payload = dict(text=texts, sampling_params=dict(
        temperature=temperature, top_k=top_k,
        max_new_tokens=128, ignore_eos=True))
    request = urllib.request.Request(url.rstrip('/')+'/generate',
        data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=600) as response:
        rows = json.load(response)
    if not isinstance(rows, list) or len(rows) != count:
        raise AssertionError(f'expected {count} complete response rows: {rows}')
    if any(len(row.get('output_ids', [])) != 128 for row in rows):
        raise AssertionError(f'wrong generated-token count: {rows}')
    print(f'passed batch={count} temperature={temperature} top_k={top_k} background_chars={len(background)}', flush=True)


# Shrink and revisit buckets after the uncaptured batch: slot reuse must not
# poison the captured graphs, and no request may be dropped or truncated.
if '--packed-prefill-only' not in sys.argv:
    for count in (1, 3, 8, 9, 3, 1):
        check_wave(count, 0, -1)

    # DSpark has separate sampled draft/verify graph owners. Exercise their
    # warmup/capture context too, including a miss and a return to captured sizes.
    # Stochastic draws need not match; complete valid responses are the invariant.
    for count in (1, 3, 9, 1):
        check_wave(count, 0.8, 20)

# Packed EXTEND must slice projected indexer rows at each request's offset,
# including unequal prompt lengths and a subsequent short request. Use a real
# document excerpt, not repeated token IDs or synthetic padding.
document = (Path(__file__).resolve().parents[2] / 'docs/ARCHITECTURE.md').read_text()
background = ('Read this architecture excerpt as background.\n\n' +
              document[:4000] + '\n\nNow answer this question clearly:\n')
for count in (3, 8):
    check_wave(count, 0, -1, background)
check_wave(1, 0, -1)
