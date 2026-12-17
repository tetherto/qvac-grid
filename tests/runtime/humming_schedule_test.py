import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/aot'))
from humming_kernels import use_whole_k_for_short_projection

entry = dict(sublayer='w2', gemm_type='indexed', activation_bits=8)
config = dict(use_stream_k=True, block_shape=[8, 256, 128], num_stages=3)
table = [[0, 100, config], [100, 200, dict(config, num_stages=2)]]
changed = use_whole_k_for_short_projection(table, entry, 384)
assert [row[2]['use_stream_k'] for row in changed] == [False, True]
assert changed[0][:2] == [0, 100] and changed[0][2] == dict(config, use_stream_k=False)
assert table[0][2]['use_stream_k']
assert use_whole_k_for_short_projection(table, entry, 385) == table
for other in [dict(sublayer='w13'), dict(gemm_type='grouped_contiguous'), dict(activation_bits=16)]:
    assert use_whole_k_for_short_projection(table, entry | other, 256) == table

calls = []
def available(config, rows):
    calls.append(rows)
    assert not config["use_stream_k"]
    return rows == 1

table = [[0, 16, config], [16, 32, config], [32, 48, dict(config, num_ctas_per_sm=3)]]
changed = use_whole_k_for_short_projection(table, entry, 256, available)
assert [c.get("num_ctas_per_sm", 1) for _, _, c in changed] == [2, 1, 3]
assert calls == [1, 17] and all(c["use_stream_k"] for _, _, c in table)
assert use_whole_k_for_short_projection(table, entry, 385, available) == table
assert use_whole_k_for_short_projection(table, entry | {"gemm_type": "grouped_contiguous"}, 256, available) == table
assert calls == [1, 17]


from humming_kernels import use_whole_gate_tiles

gate = dict(entry, sublayer='w13')
table = [[0, 10, config], [10, 50, dict(config, num_ctas_per_sm=2)],
         [50, 100, dict(config, use_stream_k=False)]]
# One N tile, four SMs. With three rows per active M tile, the estimate
# first supplies four tiles at 16 rows and eight tiles at 32 rows.
estimate = lambda rows, tile_m: (rows + 2) // 3
plan = use_whole_gate_tiles(table, gate, 256, 4, estimate)
assert [(lo, hi, c['use_stream_k']) for lo, hi, c in plan] == [
    (0, 10, True), (10, 31, True), (31, 50, False), (50, 100, False)]
# Two N tiles fill the first wave even with all rows on a single expert
# once a second M tile exists. Exercise the exact upper-inclusive split.
hot = use_whole_gate_tiles(table[:1], gate, 512, 4, lambda *_: 1)
assert [(lo, hi, c['use_stream_k']) for lo, hi, c in hot] == [(0, 8, True), (8, 10, False)]
assert table[0][2]['use_stream_k']
for other in (entry, dict(gate, activation_bits=16), dict(gate, gemm_type='grouped_contiguous')):
    assert use_whole_gate_tiles(table, other, 256, 4, estimate) == table

from humming_kernels import use_whole_grouped_tiles

grouped = dict(entry, gemm_type="grouped_contiguous")
cfg = dict(config, num_ctas_per_sm=2)
# 3 SMs * 2 CTAs, 2 N tiles. The third M tile begins at 17 local rows.
table = [[0, 8, cfg], [8, 32, cfg], [32, 64, dict(cfg, use_stream_k=False)]]
for sub in ("w13", "w2"):
    plan = use_whole_grouped_tiles(table, dict(grouped, sublayer=sub), 257, 3)
    assert [(lo, hi, c["use_stream_k"]) for lo, hi, c in plan] == [
        (0, 8, True), (8, 16, True), (16, 32, False), (32, 64, False)]
assert cfg["use_stream_k"]
assert use_whole_grouped_tiles(table, entry, 257, 3) is table
assert use_whole_grouped_tiles(table, dict(grouped, activation_bits=16), 257, 3) is table
assert all(not c["use_stream_k"] for _, _, c in use_whole_grouped_tiles(table, grouped, 2048, 3))


from humming_kernels import use_resident_down_tiles

# Four SMs, four N tiles. With two blocks already scheduled, the third
# wave fits above 16 rows and the fourth above 24, even for one hot expert.
old = dict(config, use_stream_k=False, num_ctas_per_sm=2)
table = [[0, 16, old], [16, 24, old], [24, 32, old], [32, 100, old]]
def schedule(table, candidate=entry, k=256, capacity=4):
    return use_resident_down_tiles(table, candidate, 1024, k, 4, lambda *_: capacity)
def intervals(result):
    return [(lo, hi, cfg["num_ctas_per_sm"]) for lo, hi, cfg in result]
assert intervals(schedule(table)) == [(0,16,2), (16,24,3), (24,32,4), (32,100,4)]
assert intervals(schedule([[5, 48, old]])) == [(5,16,2),(16,24,3),(24,48,4)]
assert schedule(table, capacity=1) == schedule(table, k=385) == table
assert schedule(table, candidate=grouped) is table
assert schedule(table, candidate=gate) is table
assert schedule(table, candidate=dict(entry, activation_bits=16)) is table
split_k = [[0, 64, dict(old, use_stream_k=True)]]
assert schedule(split_k) == split_k
assert all(cfg["num_ctas_per_sm"] == 2 for _, _, cfg in table)


from humming_kernels import limit_spilling_down_tiles

base = dict(old, num_ctas_per_sm=1, use_stream_k=True)
release = [[0, 100, base]]
candidate = dict(base, num_ctas_per_sm=3, use_stream_k=False)
table = [[0, 50, candidate], [50, 100, candidate]]
def selected(sizes, e=entry, k=256):
    calls = []
    def local(cfg):
        assert not cfg["use_stream_k"]
        blocks = cfg["num_ctas_per_sm"]
        calls.append(blocks)
        return sizes[blocks]
    result = limit_spilling_down_tiles(table, release, e, k, local)
    return result, calls
for sizes, expected in [({1:8, 3:488}, 1), ({1:8, 3:8}, 3), ({1:8, 3:4}, 3)]:
    result, calls = selected(sizes)
    assert [c["num_ctas_per_sm"] for _, _, c in result] == [expected]*2
    assert all(not c["use_stream_k"] for _, _, c in result)
    assert calls == [3,1,3,1]
assert selected({3:0}) == (table,[3,3])
assert selected({},k=385) == (table,[])
for other in (grouped, gate, dict(entry, activation_bits=16)):
    assert selected({}, other) == (table,[])
assert release[0][2]["use_stream_k"] and table[0][2]["num_ctas_per_sm"] == 3
