#!/usr/bin/env python3
"""Differential harness: SGLang's request cache lifecycle for a hybrid
sliding-window model vs qvac_grid::HybridPrefixCache with FULL + SWA.

Runs the real scheduler-side cache code for a model with full-attention and
sliding-window layers, with its pools on one GPU (the paged allocator and
req_to_token writers are Triton kernels; the pools are a few MB): ``Req``
(init_next_round_input), ``ScheduleBatch`` (prepare_for_extend /
prepare_for_decode with alloc_for_extend / alloc_for_decode and
maybe_evict_swa), ``ReqToTokenPool``, ``SWAKVPool``,
``SWATokenToKVPoolAllocator``, ``UnifiedRadixCache`` built as registry.py
builds it for a hybrid SWA model (FULL + SWA, sliding_window_size),
cache_unfinished_req / release_kv_cache (cache_finished_req), the decode
result processing of
``SchedulerBatchResultProcessor._handle_finish_state_updated_req``, before
every decode step ``Scheduler.update_running_batch``'s memory check
(``ScheduleBatch.check_decode_mem``, ``retract_decode`` with
``release_req``, also forced now and then, as TEST_RETRACT forces it), and
the chunked-request abort. Only the scheduler policy around them is emulated
(FIFO admission with a chunk budget, one chunked request, a running batch,
greedy lengths, aborts at random).

--spec runs DSPARK speculative decoding (verify window 6, as DeepSeek V4's
gamma 5): every decode step is ScheduleBatch.prepare_for_decode through
spec_prepare_for_decode to the real DFlashDraftInputV2.prepare_for_decode
(maybe_evict_swa, page_aligned_decode_alloc_lens with a reserve of twice the
window, add_spec_decode_headroom_pages with its default
SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES, alloc_for_spec_decode), the result
commits a random accepted run (1..6 tokens) as _resolve_spec_v2_tokens does,
check_decode_mem uses the spec_v2 estimate and release_kv_cache frees the KV
allocated ahead (_release_overallocated_kv_indices). --chunk-cache builds a
disabled UnifiedRadixCache, as
registry.py does for a hybrid SWA model with the radix cache disabled
(chunked_prefill_size = the chunk budget): no tree, out-of-window frees by
maybe_evict_swa's retire_window with no prefix sharing (kv/advance.py
retire_window_rows, also before each extend); its trace lines carry an empty
tree. The two combine.

--prefill-adder admits with the real PrefillAdder instead of the emulated
budget: add_chunked_req for the chunked request, then for each waiting request
its match and add_one_req, as _get_new_batch_prefill_raw runs them (the
request's lock taken inside add_one_req, the matched node locked around the
budget re-check), with a new-token ratio drawn per round. Each call is an op
whose trace line holds its result (AddReqResult, extend range, whether it
admitted) and the adder's budgets after it (rem_total_tokens, cur_rem_tokens,
the memory budget's remaining_window_tokens, rem_input_tokens,
rem_chunk_tokens); the replay runs qvac_grid's PrefillAdder with the prefix
cache's admission hooks.

The SWA switches stay at their defaults:
SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS on, SGLANG_SWA_EVICTION_INTERVAL
128, SGLANG_OPT_RELEASE_PREFILL_SWA off. SGLANG_INVARIANT_CHECK=2
makes the allocator's peer invariants raise, as the native allocator always
checks them.

Every cache-level call is recorded, in order, as an operation for the C++
replay (qvac_grid_swa_prefix_cache_replay), with one canonical trace line:
what the call returned (prefix length and SWA branching point,
out_cache_loc), the state of the requests it touched (req_to_token row,
committed and protected lengths, swa_evicted_seqlen, swa_branching_seqlen,
the lock receipt and the locked node), the tree (per node: parent, key
length and checksum, full and SWA values, both lock counts, the window
uuid), the access order, the SWA LRU, the evictable leaves, the sizes and
the allocator (both free lists and staged frees, both available sizes, the
full-to-SWA mapping). Rows, values and the mapping are written as runs of
consecutive slots.

The reference code runs unmodified, including its window-retirement fix
(retire_window_rows keeps whole pages of the window).
After every op the harness checks that no request owns KV held by the tree.

When a reference call raises (an assert in cache_unfinished_req, an
allocator invariant, an allocation failure), the op is recorded with an
``error`` trace line and the seed stops there; the replay must fail at the
same op. stats_<seed>.json counts the SWA paths that ran and the error.

  <out>/ops_<seed>.json        operations
  <out>/upstream_<seed>.jsonl  trace
  <out>/stats_<seed>.json      coverage and errors

Usage (with the venv of the reference checkout):
  $QVAC_GRID_TEST_UPSTREAM_VENV/bin/python \\
      tools/upstream_reference/swa_cache_lifecycle.py --seeds 0-2 \\
      --rounds 300 --page-size 64 --window 128 [--overlap] [--spec] \\
      [--chunk-cache] --device 0 --out ~/temp/swa_lifecycle
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import traceback
from pathlib import Path
from array import array
from types import SimpleNamespace

os.environ.setdefault("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "python")
# Strict: the allocator invariants (swa.peer_mapped / peer_released) raise.
os.environ["SGLANG_INVARIANT_CHECK"] = "2"
# On the GPU those checks are device-side asserts: synchronous launches make
# one raise in the op that failed it.
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

os.environ["SGLANG_RUST_BUILD_MODE"] = "never"
import sglang  # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402
PIN = SGLANG_COMMIT
source = Path(sglang.__file__).resolve().parents[2]
revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
if revision != PIN:
    raise RuntimeError(f"Expected upstream {PIN}, found {revision}")

import torch  # noqa: E402


def _int_argument(name: str, default: int) -> int:
    # Server arguments are global and published before the cache modules load.
    for index, arg in enumerate(sys.argv):
        if arg == name and index + 1 < len(sys.argv):
            return int(sys.argv[index + 1])
        if arg.startswith(name + "="):
            return int(arg.split("=", 1)[1])
    return default


PAGE_SIZE = _int_argument("--page-size", 64)
WINDOW = _int_argument("--window", 128)
DEVICE = f"cuda:{_int_argument('--device', 0)}"
# Triton launches on the current device.
torch.cuda.set_device(DEVICE)
# --spec: DSPARK with DeepSeek V4's verify window (gamma 5 + 1).
SPEC = "--spec" in sys.argv
DRAFT_TOKENS = 6
# --chunk-cache: disabled UnifiedRadixCache (radix cache disabled).
CHUNK_CACHE = "--chunk-cache" in sys.argv
# --prefill-adder: the real PrefillAdder admits.
PREFILL_ADDER = "--prefill-adder" in sys.argv
MAX_PREFILL_TOKENS = 16384
UNIT = max(PAGE_SIZE, WINDOW)


def pool_tokens(units: int, minimum: int) -> int:
    tokens = max(units * UNIT, minimum)
    return (tokens + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE


# The prefill chunk budget, also --chunked-prefill-size for maybe_evict_swa.
CHUNK_TOKENS = pool_tokens(_int_argument("--chunk-units", 3), 96)

from sglang.srt.server_args import (  # noqa: E402
    ServerArgs,
    set_global_server_args_for_scheduler,
)

_server_args = dict(model_path="dummy", page_size=PAGE_SIZE)
if SPEC:
    _server_args.update(speculative_algorithm="DSPARK", speculative_num_steps=1,
                        speculative_eagle_topk=1, speculative_num_draft_tokens=DRAFT_TOKENS,
                        speculative_draft_model_path="dummy")
if CHUNK_CACHE:
    _server_args.update(chunked_prefill_size=CHUNK_TOKENS, disable_radix_cache=True)
set_global_server_args_for_scheduler(ServerArgs(**_server_args))

from sglang.srt.beam_search.coordinator import BeamCoordinator  # noqa: E402
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import schedule_batch as schedule_batch_module  # noqa: E402
from sglang.srt.managers.schedule_batch import (  # noqa: E402
    FINISH_ABORT,
    Req,
    ScheduleBatch,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (  # noqa: E402
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_retirer import (  # noqa: E402
    RequestRetirer,
)
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder  # noqa: E402
from sglang.srt.mem_cache.allocation_sizing import get_alloc_reserve_per_decode  # noqa: E402
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator  # noqa: E402
from sglang.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from sglang.test.tree_slots import tree_slots_of  # noqa: E402
from sglang.srt.mem_cache.base_prefix_cache import DecLockRefParams  # noqa: E402
from sglang.srt.mem_cache import common as common_module  # noqa: E402
from sglang.srt.mem_cache.common import checkpoint_kv_cache  # noqa: E402
from sglang.srt.runtime_context import get_schedule  # noqa: E402
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool  # noqa: E402
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool  # noqa: E402
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool  # noqa: E402
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of  # noqa: E402
from sglang.srt.mem_cache.unified_cache.components.base import (  # noqa: E402
    ComponentType,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (  # noqa: E402
    UnifiedTreeCore,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.speculative import dflash_info_v2 as dflash_info_module  # noqa: E402
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

from sglang.srt.mem_cache import allocation as allocation_module  # noqa: E402

# Pageable host tensors: freeing a pinned one after a failed on-device
# invariant check terminates the process instead of raising. Pinning only
# makes the host-to-device copies asynchronous.
schedule_batch_module.is_pin_memory_available = lambda *args, **kwargs: False
allocation_module.is_pin_memory_available = lambda *args, **kwargs: False
dflash_info_module.is_pin_memory_available = lambda *args, **kwargs: False

# Coverage of _release_overallocated_kv_indices (release_kv_cache calls it by
# its module-global name): releases that free KV a verify step allocated ahead.
_CURRENT: list = [None]
_release_overallocated = common_module._release_overallocated_kv_indices


def _counted_release_overallocated(req, start_p, end_p, tree_cache):
    page = tree_cache.token_to_kv_pool_allocator.page_size
    if _CURRENT[0] is not None and (start_p + page - 1) // page * page < end_p:
        _CURRENT[0].count("overallocated_frees")
    return _release_overallocated(req, start_p, end_p, tree_cache)


common_module._release_overallocated_kv_indices = _counted_release_overallocated

# --pressure: short prompts that decode for many pages and few aborts, so the
# running requests outgrow the pools and update_running_batch retracts on its
# own (check_decode_mem fails), not only when forced.
PRESSURE = "--pressure" in sys.argv
ABORT_PROB = 0.002 if PRESSURE else 0.03
FORCED_RETRACT_PROB = 0.0 if PRESSURE else 0.04
FULL = ComponentType.FULL
SWA = ComponentType.SWA
# The static SWA pools' one window sub-pool, by which window sizes and a
# request's window cursor go.
WINDOW_SUB_POOL = BaseSWAKVPool.WINDOW_SUB_POOL

NUM_LAYERS = 4
FULL_LAYERS = (3,)
MAX_RUNNING = 4
RETRACT_DECODE_STEPS = envs.SGLANG_RETRACT_DECODE_STEPS.get()
assert envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get()
assert envs.SGLANG_SWA_EVICTION_INTERVAL.get() == 128
assert not envs.SGLANG_OPT_RELEASE_PREFILL_SWA.get()


def ints(values) -> list[int]:
    if isinstance(values, torch.Tensor):
        values = values.reshape(-1).tolist()
    return [int(v) for v in values]


def runs(values) -> list[list[int]]:
    """[first, count] runs of consecutive slots."""
    out: list[list[int]] = []
    for v in ints(values):
        if out and out[-1][0] + out[-1][1] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def key_checksum(tokens) -> int:
    total = 0
    for i, t in enumerate(tokens):
        total = (total + (i + 1) * int(t)) % 1000003
    return total


def free_lists(allocator):
    free = ints(allocator.free_pages)
    if hasattr(allocator, "staged_pages"):
        staged = [int(x) for t in allocator.staged_pages for x in ints(t)]
    else:
        staged = ints(allocator.release_pages)
    return free, staged


def mapping_runs(mapping) -> list[list[int]]:
    """Maximal runs of non-zero entries with consecutive indices and values."""
    values = mapping[:-1].cpu()
    index = torch.nonzero(values).flatten()
    if index.numel() == 0:
        return []
    value = values[index]
    starts = torch.ones(index.numel(), dtype=torch.bool)
    starts[1:] = (index[1:] != index[:-1] + 1) | (value[1:] != value[:-1] + 1)
    first = torch.nonzero(starts).flatten().tolist()
    bounds = first + [index.numel()]
    index, value = index.tolist(), value.tolist()
    return [[index[s], value[s], e - s] for s, e in zip(bounds, bounds[1:])]


def _sort_key(node):
    extra = node.key.extra_key
    return (0 if extra is None else 1, extra or "",
            tuple(int(t) for t in node.key.token_ids[:PAGE_SIZE]))


def dump_tree(cache):
    if CHUNK_CACHE:
        # Disabled UnifiedRadixCache publishes no prefix.
        return {}, {"tree": [], "time": [], "lru": [], "leaves": [], "sizes": []}
    core = cache.tree_core
    order = []
    index = {}
    rows = []

    def visit(node, parent_idx):
        idx = len(order)
        index[node.id] = idx
        order.append(node)
        full = node.component_data[FULL]
        swa = node.component_data[SWA]
        tokens = node.key.token_ids
        rows.append([
            parent_idx,
            len(tokens),
            key_checksum(tokens),
            None if full.value is None else runs(full.value),
            None if swa.value is None else runs(swa.value),
            int(full.lock_ref),
            int(swa.lock_ref),
            swa.metadata.get("uuid"),
        ])
        for child in sorted(node.children.values(), key=_sort_key):
            visit(child, idx)

    visit(core.root_node, -1)
    times = [index[n.id] for n in sorted(order, key=lambda n: float(n.last_access_time))]
    lru = core.lru_lists[SWA]
    pt = lru._pt
    lru_order = []
    x = lru.head.lru_next[pt]
    while x is not lru.tail:
        lru_order.append(index[x.id])
        x = x.lru_next[pt]
    leaves = sorted(index[n.id] for n in core.evictable_device_leaves)
    total_full, total_aux = core.total_size()
    sizes = [int(cache.full_evictable_size()), int(cache.full_protected_size()),
             int(cache.window_evictable_size(WINDOW_SUB_POOL)),
             int(cache.window_protected_size(WINDOW_SUB_POOL)),
             int(total_full), int(total_aux)]
    return index, {"tree": rows, "time": times, "lru": lru_order, "leaves": leaves,
                   "sizes": sizes}


class Harness:
    def __init__(self, seed: int, rounds: int, kv_tokens: int, swa_tokens: int,
                 chunk_tokens: int, overlap: bool) -> None:
        self.rng = random.Random(seed)
        self.overlap = overlap
        self.rounds = rounds
        self.chunk = chunk_tokens
        self.window = WINDOW
        self.unit = max(PAGE_SIZE, WINDOW)
        max_context = 64 * self.unit + 1024
        self.req_to_token_pool = ReqToTokenPool(
            size=MAX_RUNNING + 2, max_context_len=max_context, device=DEVICE,
            enable_memory_saver=False)
        swa_layers = [i for i in range(NUM_LAYERS) if i not in FULL_LAYERS]
        kv_pool = SWAKVPool(
            size=kv_tokens, size_swa=swa_tokens, page_size=PAGE_SIZE, dtype=torch.bfloat16,
            head_num=1, head_dim=8, swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=list(FULL_LAYERS), device=DEVICE)
        self.allocator = SWATokenToKVPoolAllocator(
            kv_tokens, swa_tokens, PAGE_SIZE, torch.bfloat16, DEVICE, kv_pool, need_sort=False)
        (self.window_sub_pool,) = self.allocator.window_pool_names()
        assert self.window_sub_pool == WINDOW_SUB_POOL
        # kv_cache_builder.py binds the tail a running request keeps of each
        # window before the tree is built; DSPARK's draft reads no window past
        # it (BaseSpecWorker.draft_window_reaches is empty).
        kv_storage_of(self.req_to_token_pool, self.allocator).bind_window_retention(
            WINDOW, None)
        self.tree = UnifiedRadixCache(params=CacheInitParams(
            disable=CHUNK_CACHE, req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator, page_size=PAGE_SIZE,
            tree_slots=tree_slots_of((FULL, SWA), window=WINDOW),
            sliding_window_size=WINDOW, chunked_prefill_size=CHUNK_TOKENS,
            eviction_policy="lru"))
        assert self.tree.supports_prefix_sharing() == (not CHUNK_CACHE)
        assert self.tree.supports_swa() and not self.tree.supports_mamba()
        self.model_config = SimpleNamespace(vocab_size=1000, is_encoder_decoder=False)
        # Scheduler.init_beam_coordinator / init_request_retirer: requests end
        # (finish, abort, retraction) through the RequestRetirer.
        beam_coordinator = BeamCoordinator(
            model_config=self.model_config, spec_algorithm=self.spec_algorithm(),
            dllm_enabled=False, max_req_len=max_context,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator, tree_cache=self.tree, future_map=None)
        self.retirer = RequestRetirer(
            tree_cache=self.tree, beam_coordinator=beam_coordinator, hisparse_coordinator=None,
            uocr_runtime=None, send_abort_output=lambda abort_req, req: None,
            stream_output=lambda *args, **kwargs: None)
        self.processor = SchedulerBatchResultProcessor(
            is_generation=True, disaggregation_mode=DisaggregationMode.NULL,
            model_config=self.model_config, token_to_kv_pool_allocator=self.allocator,
            tree_cache=self.tree, hisparse_coordinator=None,
            req_to_token_pool=self.req_to_token_pool, kv_weight_version_tracker=None,
            decode_offload_manager=None, metrics_collector=None, metrics_reporter=None,
            draft_worker=None, model_worker=None, logprob_result_processor=None,
            output_streamer=None, beam_coordinator=beam_coordinator,
            request_retirer=self.retirer, abort_request=None,
            still_in_batch=lambda req: True, prefill_launched_reqs=None)

        doc_len = max(12 * self.unit, 600)
        self.documents = [[self.rng.randrange(1, 1000) for _ in range(doc_len)]
                          for _ in range(3)]
        # prompt + outputs of finished requests: later prompts extend them, so
        # matches run into the window tombstones their decode left.
        self.finished_sequences: list[list[int]] = []
        self.waiting: list[Req] = []
        self.running: list[Req] = []
        self.chunked: Req | None = None
        self.last_extend: dict | None = None
        self.batch_id = 0
        self.next_rid = 0
        self.released: set[int] = set()
        self.requests: list[Req] = []  # every request made, for the ownership check
        self.config = {"page_size": PAGE_SIZE, "window": WINDOW, "kv_slots": kv_tokens,
                       "swa_kv_slots": swa_tokens, "overlap": overlap,
                       "retract_decode_steps": RETRACT_DECODE_STEPS,
                       "decode_alloc_reserve": get_alloc_reserve_per_decode() if SPEC else 0,
                       # DFlashDraftInputV2.prepare_for_decode's headroom
                       # pages, capped at the request table's row width.
                       "spec_decode_headroom_pages":
                           int(envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.get()) if SPEC else 0,
                       "row_capacity": int(self.req_to_token_pool.req_to_token.shape[1]),
                       "chunk_cache": CHUNK_CACHE,
                       "chunked_prefill_size": int(get_schedule().chunked_prefill_size or 0),
                       "prefill_adder": PREFILL_ADDER, "chunk_tokens": chunk_tokens,
                       "max_prefill_tokens": MAX_PREFILL_TOKENS}
        self.ops: list[dict] = []
        self.trace: list[str] = []
        self.error: str | None = None
        # Coverage: how often the paths worth testing ran. window_frees_*:
        # free_swa_segment calls of cache_unfinished_req ("insert"),
        # maybe_evict_swa ("decode") and the tree's SWA frees ("tree").
        self.stats = {"hits": 0, "hits_past_window": 0, "branching": 0, "chunks": 0,
                      "kv_evictions": 0, "swa_evictions": 0, "window_frees_insert": 0,
                      "window_frees_decode": 0, "window_frees_tree": 0,
                      "branch_inserted": 0, "dead_frees": 0, "retracts": 0,
                      "chunk_aborts": 0, "aborts": 0, "finished": 0, "tombstone_recover": 0}
        self.phase = ""
        self._instrument()
        _CURRENT[0] = self

    def full_evictable(self) -> int:
        return 0 if CHUNK_CACHE else int(self.tree.full_evictable_size())

    def swa_evictable(self) -> int:
        return 0 if CHUNK_CACHE else int(self.tree.window_evictable_size(self.window_sub_pool))

    def count(self, name: str, n: int = 1) -> None:
        self.stats[name] = self.stats.get(name, 0) + n

    def _instrument(self) -> None:
        if not CHUNK_CACHE:
            self._instrument_tree()
        alloc = self.allocator
        free_swa_segment = alloc.free_swa_segment

        def counted_free_swa_segment(free_index, *, start_pos):
            self.count(f"window_frees_{self.phase or 'tree'}")
            return free_swa_segment(free_index, start_pos=start_pos)

        alloc.free_swa_segment = counted_free_swa_segment
        free_full_segments = alloc.free_full_segments

        def counted_free_full_segments(segments):
            self.count("dead_frees")
            return free_full_segments(segments)

        alloc.free_full_segments = counted_free_full_segments

    def _instrument_tree(self) -> None:
        tree = self.tree
        evict_for_alloc = tree.evict_for_alloc

        def counted_evict_for_alloc(demand):
            # The demand names the allocation, not a shortfall: count what the
            # cache evicted for it.
            result = evict_for_alloc(demand)
            if result.num_tokens_evicted > 0:
                self.count("kv_evictions")
            if any(n > 0 for n in result.window_num_tokens_evicted.values()):
                self.count("swa_evictions")
            return result

        tree.evict_for_alloc = counted_evict_for_alloc
        insert = tree.insert

        def counted_insert(params):
            result = insert(params)
            if result.swa_branch_inserted:
                self.count("branch_inserted")
            return result

        tree.insert = counted_insert
        apply_action = tree._apply_cache_action

        def counted_apply(action):
            name = type(action).__name__
            if hasattr(action, "component_type") and name == "FreeComponentDeviceSlot":
                name += f"_{action.component_type}"
            self.count(f"action_{name}")
            return apply_action(action)

        tree._apply_cache_action = counted_apply
        swa = tree.components[SWA]
        overlap = swa.update_component_on_insert_overlap

        def counted_overlap(*args, **kwargs):
            consumed_from = overlap(*args, **kwargs)
            if consumed_from < kwargs["prefix_len"]:
                self.count("tombstone_recover")
            return consumed_from

        swa.update_component_on_insert_overlap = counted_overlap

    # ---------------------------------------------------------------- trace

    def req_state(self, req: Req, index: dict) -> dict:
        if req.rid in self.released:
            return {"rid": req.rid, "released": True}
        kv = req.kv
        allocated = kv.holds_kv
        if allocated:
            row = self.req_to_token_pool.req_to_token[kv.req_pool_idx, : kv.kv_allocated_len]
        else:
            row = [] if req.prefix_len == 0 else self.tree.prefix_device_indices(req)
        receipt = req.lock.receipt if req.lock is not None else DecLockRefParams()
        return {
            "rid": req.rid,
            "kv": runs(row),
            "committed": int(kv.kv_committed_len) if allocated else -1,
            "protected": int(kv.cache_protected_len or 0),
            "floor": int(kv.get_evicted_seqlen(self.window_sub_pool)),
            "branch": req.swa_branching_seqlen,
            "lock": [None if receipt.node_id is None else index.get(receipt.node_id, -2),
                     receipt.component_lock_uuids.get(SWA)],
            # A disabled cache has no published anchor; its internal root sentinel
            # carries no ownership and has no native request-node counterpart.
            "node": None if CHUNK_CACHE or req.last_node is None else index.get(req.last_node, -2),
        }

    def begin(self, op: dict) -> dict:
        # The op about to run, recorded as failed if it raises.
        self.current_op = op
        return op

    def record(self, op: dict, result: dict, reqs: list[Req]) -> None:
        self.current_op = None
        index, state = dump_tree(self.tree)
        alloc = self.allocator
        full_free, full_staged = free_lists(alloc.full_attn_allocator)
        swa_free, swa_staged = free_lists(alloc.swa_attn_allocator)
        mapping = alloc.full_to_swa_index_mapping
        line = {
            "result": result,
            "reqs": [self.req_state(r, index) for r in reqs],
            **state,
            "alloc": {"full_free": full_free, "full_staged": full_staged,
                      "swa_free": swa_free, "swa_staged": swa_staged,
                      "avail": [int(alloc.full_available_size()),
                                int(alloc.swa_available_size())],
                      "map": mapping_runs(mapping), "tail": int(mapping[-1])},
        }
        self.ops.append(op)
        self.trace.append(json.dumps(line, separators=(",", ":")))
        self.check_ownership()

    def record_error(self, op: dict, exc: BaseException) -> None:
        self.ops.append(op)
        self.trace.append(json.dumps({"error": True}, separators=(",", ":")))
        self.error = f"op {len(self.ops) - 1} ({op['op']}): {type(exc).__name__}: {exc}"
        self.stats["error"] = self.error
        self.stats["error_traceback"] = traceback.format_exc()

    # ------------------------------------------------------------ requests

    def new_request(self) -> Req:
        rng = self.rng
        unit = self.unit
        if PRESSURE:
            base = rng.choice(self.documents)
            shared = rng.choice([0, PAGE_SIZE // 2, PAGE_SIZE])
        elif self.finished_sequences and rng.random() < 0.3:
            base = rng.choice(self.finished_sequences)
            shared = rng.randrange(1, len(base) + 1)
            self.count("reuse_finished")
        else:
            base = rng.choice(self.documents)
            shared = rng.choice([0, PAGE_SIZE // 2, PAGE_SIZE, max(WINDOW - 1, 1), WINDOW,
                                 WINDOW + PAGE_SIZE, 2 * WINDOW + 3, 2 * unit + PAGE_SIZE,
                                 rng.randrange(1, 6 * unit)])
            shared = min(shared, len(base))
        tail = rng.randrange(1, unit + 1 if PRESSURE else 3 * unit)
        tokens = base[:shared] + [rng.randrange(1, 1000) for _ in range(tail)]
        if PRESSURE:
            max_new = rng.randrange(4 * unit, 8 * unit)
        elif rng.random() < 0.4:
            # Long enough to slide SGLANG_SWA_EVICTION_INTERVAL tokens out of
            # the window while decoding.
            max_new = rng.randrange(130 + WINDOW + PAGE_SIZE, 300 + WINDOW + 2 * PAGE_SIZE)
        else:
            max_new = rng.randrange(1, 2 * PAGE_SIZE + 4)
        sp = SamplingParams(temperature=0, max_new_tokens=max_new, ignore_eos=True)
        sp.normalize(None)
        req = Req(rid=self.next_rid, origin_input_text="",
                  origin_input_ids=array("q", tokens), sampling_params=sp)
        self.next_rid += 1
        self.requests.append(req)
        return req

    def key(self, req: Req, length: int | None = None) -> list[int]:
        tokens = list(req.origin_input_ids) + list(req.output_ids)
        return tokens if length is None else tokens[:length]

    # ------------------------------------------------------------ rounds

    def make_batch(self, reqs: list[Req]) -> ScheduleBatch:
        return ScheduleBatch.init_new(
            reqs=reqs, req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator, tree_cache=self.tree,
            model_config=self.model_config, enable_overlap=self.overlap,
            spec_algorithm=self.spec_algorithm())

    @staticmethod
    def spec_algorithm() -> SpeculativeAlgorithm:
        return SpeculativeAlgorithm.from_string("DSPARK" if SPEC else None)

    def kv_budget_ok(self, extra_tokens: int, batch_tokens: int, batch_reqs: int) -> bool:
        # Stand-in for PrefillAdder's token budget, on both pools: the extend
        # fits next to the batch's earlier ones, with a page each for
        # alloc_extend's over-estimate; the running requests' growth is left
        # to update_running_batch's retraction.
        reserve = (batch_reqs + 2) * PAGE_SIZE
        full = self.allocator.full_available_size() + self.full_evictable()
        swa = self.allocator.swa_available_size() + self.swa_evictable()
        return min(full, swa) >= batch_tokens + extra_tokens + reserve

    # Scheduler.get_next_batch_to_run: abort the chunked request if asked,
    # stash it, merge the last prefill batch into the running batch, then a
    # prefill batch if one is admitted, else the running batch's next decode
    # step (after update_running_batch's memory check).
    def next_batch(self) -> dict | None:
        req = self.chunked
        if req is not None and self.rng.random() < ABORT_PROB:
            # process_pending_chunked_abort
            key = self.key(req, req.owned_kv_len())
            op = self.begin({"op": "release", "rid": req.rid, "key": key, "insert": False})
            self.retirer.abort(req)
            self.released.add(req.rid)
            self.record(op, {}, [req])
            self.chunked = None
            self.count("chunk_aborts")
            req = None
        if req is not None and req.extend_end > req.prefix_len:
            # stash_chunked_request
            op = self.begin({"op": "cache_unfinished", "rid": req.rid,
                             "key": self.key(req, req.extend_end)})
            self.phase = "insert"
            checkpoint_kv_cache(req, self.tree)
            self.phase = ""
            self.record(op, {}, [req])
        if self.last_extend is not None:
            # filter_batch(chunked_req_to_exclude) + merge_batch
            for req in self.last_extend["reqs"]:
                if req is not self.last_extend["chunked"] and not req.finished():
                    self.running.append(req)
            self.last_extend = None
        # abort_request on a running request: it finishes with its next result.
        live = [r for r in self.running if not r.finished() and r.to_finish is None]
        if live and self.rng.random() < ABORT_PROB:
            self.rng.choice(live).request_finish(FINISH_ABORT())
            self.count("aborts")
        if self.chunked is not None or (self.waiting and self.rng.random() < 0.5):
            batch = self.adder_batch() if PREFILL_ADDER else self.prefill_batch()
            if batch is not None:
                self.last_extend = batch
                return batch
        # update_running_batch: filter_batch drops finished requests.
        self.running = [r for r in self.running if not r.finished()]
        if not self.running:
            return None
        self.update_running_batch()
        if not self.running:
            return None
        return self.verify_batch() if SPEC else self.decode_batch()

    def update_running_batch(self) -> None:
        # Scheduler.update_running_batch: check_decode_mem (it evicts), and
        # retract_decode when it fails or, now and then, when forced (as
        # TEST_RETRACT forces it).
        batch = self.running_batch()
        forced = len(batch.reqs) > 1 and self.rng.random() < FORCED_RETRACT_PROB
        op = self.begin({
            "op": "update_running_batch", "forced": forced,
            "rows": [{"rid": r.rid, "origin": len(r.origin_input_ids),
                      "output": len(r.output_ids), "max_new": r.sampling_params.max_new_tokens,
                      "committed": int(r.kv.kv_committed_len),
                      "allocated": int(r.kv.kv_allocated_len)} for r in batch.reqs]})
        self.count("retract_checks")
        fits = batch.check_decode_mem()
        result = {"fits": bool(fits), "retracted": [], "aborted": [],
                  "kept": [r.rid for r in batch.reqs]}
        touched = list(batch.reqs)
        if not fits or forced:
            kept: list[int] = []

            def capture_filter(chunked_req_to_exclude=None, keep_indices=None):
                kept.extend(keep_indices)

            batch.filter_batch = capture_filter
            retracted, _, to_abort = batch.retract_decode(self.retirer)
            self.count("retracts", len(retracted))
            self.count("forced_retractions", int(fits))
            self.count("natural_retractions", int(not fits))
            self.count("retract_aborts", len(to_abort))
            for req in to_abort:
                self.released.add(req.rid)
            self.running = [batch.reqs[i] for i in kept]
            # _add_request_to_queue(req, is_retracted=True)
            self.waiting.extend(retracted)
            result.update(retracted=[r.rid for r in retracted],
                          aborted=[r.rid for r in to_abort],
                          kept=[r.rid for r in self.running])
        self.record(op, result, touched)

    def prefill_batch(self) -> dict | None:
        can_run: list[Req] = []
        rem = self.chunk
        if self.chunked is not None:
            req = self.chunked
            req.init_next_round_input()
            prefix = req.prefix_len
            remaining = len(req.full_untruncated_fill_ids) - prefix
            new_len = min(remaining, rem)
            # Only what the pools can take now (with alloc_extend's
            # over-estimate), page-aligned; nothing this round if no page fits.
            room = min(self.allocator.full_available_size() + self.full_evictable(),
                       self.allocator.swa_available_size() + self.swa_evictable()) - 2 * PAGE_SIZE
            if new_len > room:
                new_len = max(0, (prefix + room) // PAGE_SIZE * PAGE_SIZE - prefix)
            if new_len == 0:
                return None
            req.extend_end = prefix + new_len
            rem -= new_len
            can_run.append(req)
            self.chunked = None if new_len == remaining else req

        if self.waiting and rem > 0:
            admitted = []
            for req in self.waiting:
                if len(self.running) + len(can_run) >= MAX_RUNNING or rem <= 0:
                    break
                limit = req._compute_max_prefix_len(len(self.key(req)))
                op = self.begin({"op": "match", "rid": req.rid, "key": self.key(req),
                                 "limit": limit})
                req.init_next_round_input(self.tree)
                self.record(op, {"prefix": req.prefix_len,
                                 "branch": req.swa_branching_seqlen}, [req])
                prefix = req.prefix_len
                self.stats["hits"] += prefix > 0
                self.stats["hits_past_window"] += prefix > WINDOW + PAGE_SIZE
                self.stats["branching"] += req.swa_branching_seqlen is not None
                extend = len(req.full_untruncated_fill_ids) - prefix
                chunk = None
                if extend > rem:
                    if self.chunked is not None:
                        chunk = 0
                    else:
                        end = (prefix + rem // PAGE_SIZE * PAGE_SIZE) // PAGE_SIZE * PAGE_SIZE
                        chunk = end - prefix
                if chunk == 0 or not self.kv_budget_ok(min(extend, rem), self.chunk - rem,
                                                       len(can_run)):
                    self.record({"op": "not_admitted", "rid": req.rid}, {}, [])
                    break
                if chunk is None:
                    req.extend_end = len(req.full_untruncated_fill_ids)
                    rem -= extend
                else:
                    req.extend_end = prefix + chunk
                    rem -= chunk
                    self.chunked = req
                    self.stats["chunks"] += 1
                op = self.begin({"op": "admit", "rid": req.rid})
                req.lock = self.tree.lock(req.last_node)
                self.record(op, {}, [req])
                can_run.append(req)
                admitted.append(req)
            self.waiting = [r for r in self.waiting if r not in admitted]
        if not can_run:
            return None

        batch = self.make_batch(can_run)
        op = self.begin({"op": "extend",
                         "rows": [{"rid": r.rid, "prefix": r.prefix_len,
                                   "extend": r.extend_len} for r in can_run]})
        # The chunk cache's maybe_evict_swa frees before the allocation
        # (window_frees_extend, or window_frees_extend_overlap for its
        # overlap arm).
        self.phase = ("extend_overlap" if self.overlap else "extend") if CHUNK_CACHE else ""
        batch.prepare_for_extend()
        self.phase = ""
        out = ints(batch.out_cache_loc)
        rows, offset = [], 0
        for req in can_run:
            length = req.extend_len
            rows.append(runs(out[offset: offset + length]))
            offset += length
        self.record(op, {"out": rows}, can_run)
        return {"kind": "extend", "batch": batch, "reqs": can_run, "chunked": self.chunked}

    def adder_budgets(self, adder: PrefillAdder) -> dict:
        def fmt(value):
            return None if value is None else f"{float(value):.6f}"
        return {"rem_total": fmt(adder.rem_total_tokens), "cur_rem": int(adder.cur_rem_tokens),
                "rem_swa": int(adder.memory_budget.remaining_window_tokens), "rem_input": int(adder.rem_input_tokens),
                "rem_chunk": None if adder.rem_chunk_tokens is None else int(adder.rem_chunk_tokens)}

    def adder_batch(self) -> dict | None:
        # Scheduler._get_new_batch_prefill_raw with the real PrefillAdder.
        ratio = self.rng.choice([0.7, 0.35, 0.098])
        # The running batch after filter_batch (finished requests left it);
        # PrefillAdder reads its requests' remaining tokens.
        live = [r for r in self.running if not r.finished()]
        running = SimpleNamespace(reqs=live, batch_size=lambda: len(live))
        op = self.begin({"op": "admission_begin", "ratio": ratio,
                         "running": [{"rid": r.rid, "origin": len(r.origin_input_ids),
                                      "output": len(r.output_ids),
                                      "max_new": r.sampling_params.max_new_tokens,
                                      "ignore_eos": r.sampling_params.ignore_eos}
                                     for r in live]})
        adder = PrefillAdder(PAGE_SIZE, self.tree, self.allocator, running, ratio,
                             MAX_PREFILL_TOKENS, self.chunk)
        self.record(op, self.adder_budgets(adder), [])
        can_run: list[Req] = []
        if self.chunked is not None:
            req = self.chunked
            req.init_next_round_input()
            prefix = req.prefix_len
            op = self.begin({"op": "add_chunked_req", "rid": req.rid, "prefix": prefix,
                             "fill": len(req.full_untruncated_fill_ids),
                             "max_new": req.sampling_params.max_new_tokens,
                             "ignore_eos": req.sampling_params.ignore_eos})
            before = len(adder.can_run_list)
            self.chunked = adder.add_chunked_req(req)
            admitted = len(adder.can_run_list) != before
            self.count("adder_chunked")
            self.record(op, {"admitted": admitted,
                             "range": [req.prefix_len, req.extend_end]
                             if admitted else None,
                             "chunked": self.chunked is not None,
                             **self.adder_budgets(adder)}, [req])
        admitted_reqs = []
        # A parked chunk found no budget in this pass: admit no one ahead of it.
        chunk_parked = self.chunked is not None and self.chunked not in adder.can_run_list
        for req in self.waiting:
            if chunk_parked:
                break
            if len(self.running) + len(adder.can_run_list) >= MAX_RUNNING:
                break
            limit = req._compute_max_prefix_len(len(self.key(req)))
            op = self.begin({"op": "match", "rid": req.rid, "key": self.key(req), "limit": limit})
            req.init_next_round_input(self.tree)
            self.record(op, {"prefix": req.prefix_len,
                             "branch": req.swa_branching_seqlen}, [req])
            prefix = req.prefix_len
            self.stats["hits"] += prefix > 0
            self.stats["hits_past_window"] += prefix > WINDOW + PAGE_SIZE
            self.stats["branching"] += req.swa_branching_seqlen is not None
            op = self.begin({"op": "add_one_req", "rid": req.rid,
                             "origin": len(req.origin_input_ids), "output": len(req.output_ids),
                             "max_new": req.sampling_params.max_new_tokens,
                             "ignore_eos": req.sampling_params.ignore_eos})
            before = len(adder.can_run_list)
            result = adder.add_one_req(req, self.chunked is not None, None)
            admitted = len(adder.can_run_list) != before
            self.count(f"adder_{result.name.lower()}")
            if admitted and adder.new_chunked_req is req:
                self.chunked = req
                self.stats["chunks"] += 1
            self.record(op, {"result": result.name, "admitted": admitted,
                             "range": [req.prefix_len, req.extend_end]
                             if admitted else None,
                             **self.adder_budgets(adder)}, [req] if admitted else [])
            if admitted:
                admitted_reqs.append(req)
            else:
                self.record({"op": "not_admitted", "rid": req.rid}, {}, [])
            if result != AddReqResult.CONTINUE:
                break
        self.waiting = [r for r in self.waiting if r not in admitted_reqs]
        can_run = list(adder.can_run_list)
        if not can_run:
            return None
        batch = self.make_batch(can_run)
        op = self.begin({"op": "extend",
                         "rows": [{"rid": r.rid, "prefix": r.prefix_len,
                                   "extend": r.extend_len} for r in can_run]})
        self.phase = ("extend_overlap" if self.overlap else "extend") if CHUNK_CACHE else ""
        batch.prepare_for_extend()
        self.phase = ""
        out = ints(batch.out_cache_loc)
        rows, offset = [], 0
        for req in can_run:
            length = req.extend_len
            rows.append(runs(out[offset: offset + length]))
            offset += length
        self.record(op, {"out": rows}, can_run)
        return {"kind": "extend", "batch": batch, "reqs": can_run, "chunked": self.chunked}

    def running_batch(self) -> ScheduleBatch:
        reqs = list(self.running)
        batch = self.make_batch(reqs)
        batch.req_pool_indices_cpu = torch.tensor([r.kv.req_pool_idx for r in reqs],
                                                  dtype=torch.int64)
        batch.req_pool_indices = batch.req_pool_indices_cpu.to(DEVICE)
        seq_lens = [int(r.kv.kv_committed_len) for r in reqs]
        batch.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        batch.seq_lens = batch.seq_lens_cpu.to(DEVICE)
        batch.orig_seq_lens = batch.seq_lens.to(torch.int32)
        # Under overlap a request's prefill result may still be pending.
        batch.output_ids = torch.tensor([r.output_ids[-1] if r.output_ids else 0 for r in reqs],
                                        dtype=torch.int64, device=DEVICE)
        batch.sampling_info = SimpleNamespace(
            penalizer_orchestrator=SimpleNamespace(is_required=False))
        if SPEC:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(torch.device(DEVICE))
        return batch

    def decode_batch(self) -> dict:
        batch = self.running_batch()
        self.batch_id += 1
        op = self.begin({"op": "decode", "batch": self.batch_id,
                         "rids": [r.rid for r in batch.reqs],
                         "seqlens": [int(r.seqlen) for r in batch.reqs]})
        self.phase = "decode"
        batch.prepare_for_decode()
        self.phase = ""
        self.record(op, {"out": ints(batch.out_cache_loc)}, batch.reqs)
        return {"kind": "decode", "batch": batch, "id": self.batch_id}

    def verify_batch(self) -> dict:
        # prepare_for_decode -> spec_prepare_for_decode ->
        # DFlashDraftInputV2.prepare_for_decode: maybe_evict_swa, allocate ahead.
        batch = self.running_batch()
        self.batch_id += 1
        op = self.begin({"op": "verify", "batch": self.batch_id,
                         "rids": [r.rid for r in batch.reqs], "draft_tokens": DRAFT_TOKENS,
                         "seqlens": [int(r.seqlen) for r in batch.reqs]})
        self.phase = "decode"
        batch.prepare_for_decode()
        self.phase = ""
        self.count("verify_steps")
        result = {}
        if not self.overlap:
            # alloc_verify_window: the verify positions from the committed
            # length (under overlap that is the previous step's, known on the
            # device only).
            out = []
            for req in batch.reqs:
                start = int(req.kv.kv_committed_len)
                row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
                out.append(ints(row[start: start + DRAFT_TOKENS]))
            result = {"out": out}
        self.record(op, result, batch.reqs)
        return {"kind": "verify", "batch": batch, "id": self.batch_id}

    # ------------------------------------------------------- result processing

    def process(self, launched: dict) -> None:
        getattr(self, f"process_{launched['kind']}")(launched)

    def process_extend(self, launched: dict) -> None:
        # process_batch_result_prefill
        self.begin({"op": "free_group_begin"})
        self.allocator.free_group_begin()
        self.record({"op": "free_group_begin"}, {}, [])
        for req in launched["reqs"]:
            # A middle chunk, or (under overlap) a request retracted or
            # finished since the batch launched.
            if (req is launched["chunked"] or req.rid in self.released or req.is_retracted
                    or req.finished()):
                continue
            req.output_ids.append(self.rng.randrange(1, 1000))
            req.update_finish_state()
            if req.finished():
                key = self.key(req, req.owned_kv_len())
                op = self.begin({"op": "release", "rid": req.rid, "key": key, "insert": True})
                self.retirer.release(req, checkpoint=True)
                self.released.add(req.rid)
                self.finish(req)
                self.record(op, {}, [req])
            else:
                op = self.begin({"op": "cache_unfinished", "rid": req.rid,
                                 "key": self.key(req, req.extend_end)})
                self.phase = "insert"
                checkpoint_kv_cache(req, self.tree)
                self.phase = ""
                self.record(op, {}, [req])
        self.begin({"op": "free_group_end"})
        self.allocator.free_group_end()
        self.record({"op": "free_group_end"}, {}, [])

    def process_decode(self, launched: dict) -> None:
        # process_batch_result_decode
        batch = launched["batch"]
        self.begin({"op": "free_group_begin"})
        self.allocator.free_group_begin()
        self.record({"op": "free_group_begin"}, {}, [])
        result = SimpleNamespace(num_correct_drafts_per_req_cpu=None, grammar_retained_tokens=None, num_non_draft_tokens_per_req=1)
        for i, req in enumerate(batch.reqs):
            if self.overlap and (req.finished() or req.is_retracted):
                continue
            req.output_ids.append(self.rng.randrange(1, 1000))
            req.update_finish_state(1)
            finished = req.finished()
            key = self.key(req, req.owned_kv_len())
            op = self.begin({"op": "decode_result", "batch": launched["id"], "rid": req.rid,
                             "index": i, "finished": finished, "key": key})
            self.processor._handle_finish_state_updated_req(req, batch, result, i, None)
            if finished:
                self.released.add(req.rid)
                self.finish(req)
            self.record(op, {}, [req])
        self.begin({"op": "free_group_end"})
        self.allocator.free_group_end()
        self.record({"op": "free_group_end"}, {}, [])

    def process_verify(self, launched: dict) -> None:
        # process_batch_result_decode (spec v2): _resolve_spec_v2_tokens
        # commits the accepted run (drafts + bonus) of every row still
        # running, then each row's finish and release.
        batch = launched["batch"]
        accept = [self.rng.randint(1, DRAFT_TOKENS) for _ in batch.reqs]
        result = SimpleNamespace(num_correct_drafts_per_req_cpu=[a - 1 for a in accept], grammar_retained_tokens=None, num_non_draft_tokens_per_req=1)
        for req, a in zip(batch.reqs, accept):
            if not req.finished() and not req.is_retracted:
                req.kv.commit_decode(a)
        self.begin({"op": "free_group_begin"})
        self.allocator.free_group_begin()
        self.record({"op": "free_group_begin"}, {}, [])
        for i, req in enumerate(batch.reqs):
            if self.overlap and (req.finished() or req.is_retracted):
                continue
            req.output_ids.extend(self.rng.randrange(1, 1000) for _ in range(accept[i]))
            req.update_finish_state(accept[i])
            finished = req.finished()
            key = self.key(req, req.owned_kv_len())
            op = self.begin({"op": "verify_result", "batch": launched["id"], "rid": req.rid,
                             "index": i, "accept": accept[i], "finished": finished,
                             "key": key})
            self.processor._handle_finish_state_updated_req(req, batch, result, i, None)
            if finished:
                self.released.add(req.rid)
                self.finish(req)
            self.record(op, {}, [req])
        self.begin({"op": "free_group_end"})
        self.allocator.free_group_end()
        self.record({"op": "free_group_end"}, {}, [])

    def finish(self, req: Req) -> None:
        self.count("finished")
        self.finished_sequences.append(self.key(req))
        del self.finished_sequences[:-8]

    # Scheduler.event_loop_normal / event_loop_overlap: under overlap the
    # next batch is prepared before the last one's result is processed.
    def run(self) -> None:
        last = None
        for _ in range(self.rounds):
            for _ in range(self.rng.choice([0, 0, 1, 2])):
                self.waiting.append(self.new_request())
            launched = self.next_batch()
            if self.overlap:
                if last is not None:
                    self.process(last)
                last = launched
            elif launched is not None:
                self.process(launched)
        if last is not None:
            self.process(last)

    def check_ownership(self) -> None:
        """After every op: no request owns (above its cache_protected_len) KV
        slots the tree holds. Without the window-retirement fix the cache
        breaks this when its uncapped out-of-window threshold leaves a leaf
        the rematch rejects; from there it frees KV the tree holds, its free
        lists can hand out a page twice, and a duplicate in one allocation
        makes its mapping scatter's result undefined, so the seed stops at the
        op that created the shared ownership (with the fix, that op is a
        failure)."""
        if CHUNK_CACHE:
            return  # no tree
        held: set[int] = set()
        stack = [self.tree.tree_core.root_node]
        while stack:
            node = stack.pop()
            value = node.component_data[FULL].value
            if value is not None:
                held.update(ints(value))
            stack.extend(node.children.values())
        for req in self.requests:
            kv = req.kv
            if req.rid in self.released or not kv.holds_kv:
                continue
            own = set(ints(self.req_to_token_pool.req_to_token[
                kv.req_pool_idx, kv.cache_protected_len: kv.kv_allocated_len]))
            shared = own & held
            if shared:
                self.stats["shared_ownership"] = (
                    f"op {len(self.ops) - 1}: request {req.rid} owns {len(shared)} KV slots "
                    f"the tree holds (protected {kv.cache_protected_len})")
                raise StopSeed()

    def run_guarded(self) -> None:
        # A reference call that raises is recorded as a failed op; the seed
        # stops there, as it does after an op that leaves KV owned twice.
        self.current_op = None
        try:
            self.run()
        except StopSeed:
            pass
        except Exception as exc:  # noqa: BLE001 - each reference failure is data
            if self.current_op is None:
                raise  # the harness itself failed
            self.record_error(self.current_op, exc)


class StopSeed(Exception):
    pass


def parse_seeds(text):
    if "-" in text:
        first, last = text.split("-")
        return list(range(int(first), int(last) + 1))
    return [int(s) for s in text.split(",")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0-2")
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    # The full pool only 1.5x the SWA pool, so both run short: SWA from the
    # requests' windows, full from the tombstoned prefixes the tree keeps.
    parser.add_argument("--kv-units", type=int, default=24,
                        help="full KV pool in max(page, window) units")
    parser.add_argument("--swa-units", type=int, default=16,
                        help="SWA KV pool in max(page, window) units")
    parser.add_argument("--chunk-units", type=int, default=3,
                        help="prefill chunk budget in max(page, window) units")
    parser.add_argument("--overlap", action="store_true",
                        help="overlap scheduling (event_loop_overlap order)")
    parser.add_argument("--pressure", action="store_true",
                        help="requests that outgrow the pools (parsed before import)")
    parser.add_argument("--spec", action="store_true",
                        help="DSPARK speculative decoding (parsed before import)")
    parser.add_argument("--chunk-cache", action="store_true",
                        help="UnifiedRadixCache with prefix sharing disabled (parsed before import)")
    parser.add_argument("--prefill-adder", action="store_true",
                        help="admission by upstream's PrefillAdder (parsed before import)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    # The floors keep the default workload's long prompts schedulable; the
    # pressure workload's short prompts take the pools as the units give them.
    kv_tokens = pool_tokens(args.kv_units, 0 if PRESSURE else 2048)
    swa_tokens = pool_tokens(args.swa_units, 0 if PRESSURE else 1024)
    chunk_tokens = CHUNK_TOKENS
    seeds = parse_seeds(args.seeds)
    for k, seed in enumerate(seeds):
        harness = Harness(seed, args.rounds, kv_tokens, swa_tokens, chunk_tokens, args.overlap)
        harness.run_guarded()
        with open(os.path.join(args.out, f"ops_{seed}.json"), "w") as f:
            json.dump({"config": harness.config, "ops": harness.ops}, f)
        with open(os.path.join(args.out, f"upstream_{seed}.jsonl"), "w") as f:
            f.write("\n".join(harness.trace) + "\n")
        with open(os.path.join(args.out, f"stats_{seed}.json"), "w") as f:
            json.dump(harness.stats, f)
        print(f"seed {seed}: {len(harness.ops)} ops"
              + (f", upstream error at {harness.error}" if harness.error else "")
              + (f", stopped at {harness.stats['shared_ownership']}"
                 if "shared_ownership" in harness.stats else ""),
              file=sys.stderr)
        if harness.error:
            # A failed invariant check on the GPU is a device-side assert,
            # which leaves the CUDA context unusable: go on with the remaining
            # seeds in a fresh process, and skip the interpreter's CUDA
            # teardown.
            sys.stdout.flush()
            sys.stderr.flush()
            if k + 1 < len(seeds):
                os.execv(sys.executable, [sys.executable, "-W", "ignore"]
                         + _with_seeds(sys.argv, seeds[k + 1:]))
            os._exit(0)
    return 0


def _with_seeds(argv: list[str], seeds: list[int]) -> list[str]:
    out, skip = [], False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg == "--seeds":
            skip = True
            continue
        if not arg.startswith("--seeds="):
            out.append(arg)
    return out + ["--seeds", ",".join(str(s) for s in seeds)]


if __name__ == "__main__":
    raise SystemExit(main())
