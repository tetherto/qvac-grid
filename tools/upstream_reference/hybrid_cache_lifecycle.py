#!/usr/bin/env python3
"""Differential harness: SGLang's request cache lifecycle vs
qvac_grid::HybridPrefixCache.

Runs the real scheduler-side cache code for a hybrid (full attention +
recurrent) model with --mamba-radix-cache-strategy extra_buffer, with its
pools on one GPU (the allocator and req_to_token writers are Triton kernels;
the pools are a few MB): ``Req`` (init_next_round_input), ``ScheduleBatch``
(prepare_for_extend / prepare_for_decode, with alloc_for_extend /
alloc_for_decode and the mamba track and copy-on-write bookkeeping),
``HybridReqToTokenPool``, ``PagedTokenToKVPoolAllocator`` (or
``TokenToKVPoolAllocator`` at page 1), ``UnifiedRadixCache`` (FULL + MAMBA),
checkpoint_kv_cache / release_kv_cache, the decode result processing of
``SchedulerBatchResultProcessor._handle_finish_state_updated_req``, and before
every decode step ``Scheduler.update_running_batch``'s memory check
(``ScheduleBatch.check_decode_mem``, ``retract_decode`` with ``release_req``,
also forced now and then, as TEST_RETRACT forces it). Aborts follow
``Scheduler.abort_request``: a running request finishes through
``request_finish`` with its next result, the chunked request is released
without inserting (``process_pending_chunked_abort``,
``RequestRetirer.abort``). Only the scheduler policy around them is emulated
(FIFO admission with a chunk budget, one chunked request, a running batch,
greedy lengths).

Every cache-level call is recorded, in order, as an operation for the C++
replay (qvac_grid_hybrid_prefix_cache_replay), together with one canonical
trace line: what the call returned (prefix length, out_cache_loc, track
plan, copy-on-write sources and clears), the state of the requests it
touched (req_to_token row, protected length, recurrent slots, track
bookkeeping) and the free lists and tree sizes after it.

  <out>/ops_<seed>.json        operations
  <out>/upstream_<seed>.jsonl  trace

Usage (with the venv of the reference checkout):
  $QVAC_GRID_TEST_UPSTREAM_VENV/bin/python \\
      tools/upstream_reference/hybrid_cache_lifecycle.py --seeds 0-4 \\
      --rounds 200 --page-size 64 [--overlap] [--spec] \\
      [--checkpoints-level 2|3] --device 0 --out ~/temp/lifecycle
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "python")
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
DEVICE = f"cuda:{_int_argument('--device', 0)}"
# Triton launches on the current device.
torch.cuda.set_device(DEVICE)
# --spec: EAGLE-style speculative decoding (3 steps, top-1, 4 draft tokens),
# as Qwen4Exp's MTP runs it.
SPEC = "--spec" in sys.argv
DRAFT_TOKENS = 4
# --pressure: short prompts that decode for many pages and few aborts, so the
# running requests outgrow the KV pool and update_running_batch retracts on
# its own (check_decode_mem fails), not only when forced.
PRESSURE = "--pressure" in sys.argv
ABORT_PROB = 0.002 if PRESSURE else 0.03
FORCED_RETRACT_PROB = 0.0 if PRESSURE else 0.01

from sglang.srt.server_args import (  # noqa: E402
    ServerArgs,
    set_global_server_args_for_scheduler,
)

_spec_args = dict(speculative_algorithm="EAGLE", speculative_num_steps=3,
                  speculative_eagle_topk=1, speculative_num_draft_tokens=DRAFT_TOKENS,
                  speculative_draft_model_path="dummy") if SPEC else {}
# --checkpoints-level (--hybrid-cache-checkpoints-level): 3, every prefill
# chunk and decode tracking boundary checkpoints; 2, the flag's default, only
# branching points and request ends, with a soft cap of one state per path.
CHECKPOINTS_LEVEL = _int_argument("--checkpoints-level", 3)
if CHECKPOINTS_LEVEL not in (2, 3):
    raise SystemExit("--checkpoints-level must be 2 or 3")
_server_args = ServerArgs(model_path="dummy", page_size=PAGE_SIZE,
                          mamba_radix_cache_strategy="extra_buffer",
                          hybrid_cache_checkpoints_level=CHECKPOINTS_LEVEL, **_spec_args)
# A dummy HF config: the FLA chunk size as mamba_cache_chunk_size.
_server_args._mamba_cache_chunk_size = max(64, PAGE_SIZE)
set_global_server_args_for_scheduler(_server_args)

from sglang.srt.beam_search.coordinator import BeamCoordinator  # noqa: E402
from sglang.srt.configs.mamba_utils import (  # noqa: E402
    Mamba2CacheParams,
    Mamba2StateShape,
)
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch  # noqa: E402
from sglang.srt.managers.scheduler_components.batch_result_processor import (  # noqa: E402
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_retirer import (  # noqa: E402
    RequestRetirer,
)
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator  # noqa: E402
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator  # noqa: E402
from sglang.test.tree_slots import tree_slots_of
from sglang.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from sglang.srt.mem_cache.common import checkpoint_kv_cache  # noqa: E402
from sglang.srt.mem_cache.memory_pool import (  # noqa: E402
    HybridLinearKVPool,
    HybridReqToTokenPool,
)
from sglang.srt.mem_cache.unified_cache.components.base import (  # noqa: E402
    ComponentType,
)
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of  # noqa: E402
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from sglang.srt.mem_cache.allocation_sizing import get_alloc_reserve_per_decode  # noqa: E402
from sglang.srt.runtime_context import get_exec  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

FULL = ComponentType.FULL
MAMBA = ComponentType.MAMBA

NUM_LAYERS = 4
FULL_LAYERS = (3,)
MAX_RUNNING = 4


def ints(tensor) -> list[int]:
    return [int(v) for v in tensor.reshape(-1).tolist()]


class Harness:
    def __init__(self, seed: int, rounds: int, kv_pages: int, mamba_slots: int,
                 chunk_pages: int, overlap: bool) -> None:
        assert get_exec().mamba.enable_mamba_extra_buffer
        self.rng = random.Random(seed)
        self.overlap = overlap
        self.rounds = rounds
        self.chunk = chunk_pages * PAGE_SIZE
        kv_size = kv_pages * PAGE_SIZE
        max_context = 64 * PAGE_SIZE
        with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
            shape = Mamba2StateShape.create(
                tp_world_size=1, intermediate_size=64, n_groups=1, num_heads=2,
                head_dim=16, state_size=16, conv_kernel=4)
            non_full = [i for i in range(NUM_LAYERS) if i not in FULL_LAYERS]
            params = Mamba2CacheParams(shape=shape, layers=non_full)
        self.req_to_token_pool = HybridReqToTokenPool(
            size=MAX_RUNNING + 2, mamba_size=mamba_slots,
            mamba_spec_state_size=MAX_RUNNING + 2, max_context_len=max_context,
            device=DEVICE, enable_memory_saver=False, cache_params=params,
            mamba_layer_ids=non_full, enable_mamba_extra_buffer=True,
            speculative_num_draft_tokens=3)
        kv_pool = HybridLinearKVPool(
            size=kv_size, dtype=torch.bfloat16, page_size=PAGE_SIZE, head_num=1,
            head_dim=8, full_attention_layer_ids=list(FULL_LAYERS), device=DEVICE,
            enable_memory_saver=False, mamba_pool=self.req_to_token_pool.mamba_pool)
        if PAGE_SIZE == 1:
            self.allocator = TokenToKVPoolAllocator(
                size=kv_size, dtype=torch.bfloat16, device=DEVICE, kvcache=kv_pool,
                need_sort=False)
        else:
            self.allocator = PagedTokenToKVPoolAllocator(
                kv_size, PAGE_SIZE, torch.bfloat16, DEVICE, kv_pool, need_sort=False)
        self.allocator.state = self.req_to_token_pool.state
        self.tree = UnifiedRadixCache(params=CacheInitParams(
            disable=False, req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator, page_size=PAGE_SIZE,
            tree_slots=tree_slots_of((FULL, MAMBA)), enable_mamba_extra_buffer=True,
            eviction_policy="lru"))
        self.model_config = SimpleNamespace(
            vocab_size=1000, is_encoder_decoder=False,
            hf_text_config=SimpleNamespace(mamba_chunk_size=64))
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

        self.documents = [[self.rng.randrange(1, 1000) for _ in range(12 * PAGE_SIZE)]
                          for _ in range(3)]
        self.waiting: list[Req] = []
        self.running: list[Req] = []
        self.chunked: Req | None = None
        self.last_extend: dict | None = None
        self.batch_id = 0
        self.next_rid = 0
        self.released: set[int] = set()
        self.config = {"page_size": PAGE_SIZE, "kv_slots": kv_size,
                       "retract_decode_steps": envs.SGLANG_RETRACT_DECODE_STEPS.get(),
                       "mamba_slots": mamba_slots,
                       "checkpoint_grid": int(self.tree.components[MAMBA].mamba_checkpoint_grid),
                       "track_interval": 256 if PAGE_SIZE <= 256 else PAGE_SIZE,
                       "decode_alloc_reserve": get_alloc_reserve_per_decode() if SPEC else 0,
                       "checkpoints_level": int(self.tree.components[MAMBA].checkpoints_level),
                       "overlap": overlap}
        self.ops: list[dict] = []
        self.trace: list[str] = []
        # Coverage: how often the paths worth testing ran.
        self.stats = {"kv_evictions": 0, "mamba_evictions": 0, "hits": 0, "cow": 0,
                      "branching": 0, "chunks": 0, "tracked": 0, "retract_checks": 0,
                      "retractions": 0, "retracted": 0, "forced_retractions": 0,
                      "natural_retractions": 0,
                      "retract_aborts": 0, "aborts": 0, "chunk_aborts": 0}
        evict_for_alloc = self.tree.evict_for_alloc

        def counted_evict_for_alloc(demand):
            # The demand names the allocation, not a shortfall: count what the
            # cache evicted for it.
            result = evict_for_alloc(demand)
            if result.num_tokens_evicted > 0:
                self.stats["kv_evictions"] += 1
            if result.mamba_num_evicted > 0:
                self.stats["mamba_evictions"] += 1
            return result

        self.tree.evict_for_alloc = counted_evict_for_alloc

    # ---------------------------------------------------------------- trace

    def req_state(self, req: Req) -> dict:
        if req.rid in self.released:
            return {"rid": req.rid, "released": True}
        kv = req.kv
        # Before its first extend a request holds only the matched prefix.
        allocated = kv.req_pool_idx is not None
        if allocated:
            row = ints(self.req_to_token_pool.req_to_token[kv.req_pool_idx, : kv.kv_allocated_len])
        else:
            row = ints(self.tree.prefix_device_indices(req)) if req.prefix_len else []
        pp = kv.mamba_ping_pong_track_buffer
        return {
            "rid": req.rid,
            "kv": row,
            "committed": int(kv.kv_committed_len) if allocated else -1,
            "protected": int(kv.cache_protected_len or 0),
            "mamba": -1 if kv.mamba_pool_idx is None else int(kv.mamba_pool_idx),
            "pp": [-1, -1] if pp is None else ints(pp),
            "next": -1 if kv.mamba_next_track_idx is None else int(kv.mamba_next_track_idx),
            "last": -1 if kv.mamba_last_track_idx is None else int(kv.mamba_last_track_idx),
            "track": kv.mamba_last_track_seqlen,
        }

    def record(self, op: dict, result: dict, reqs: list[Req]) -> None:
        tree = self.tree
        line = {
            "result": result,
            "reqs": [self.req_state(r) for r in reqs],
            "kv_free": ints(self.allocator.free_pages) if PAGE_SIZE > 1
            else ints(self.allocator.free_pages),
            "mamba_free": ints(self.req_to_token_pool.mamba_allocator.free_slots),
            "tree": [int(tree.full_evictable_size()), int(tree.full_protected_size()),
                     int(tree.mamba_evictable_size()), int(tree.mamba_protected_size())],
        }
        self.ops.append(op)
        self.trace.append(json.dumps(line, separators=(",", ":")))

    # ------------------------------------------------------------ requests

    def new_request(self) -> Req:
        doc = self.rng.choice(self.documents)
        if PRESSURE:
            shared = self.rng.choice([0, PAGE_SIZE // 2, PAGE_SIZE])
            tail = self.rng.randrange(1, PAGE_SIZE)
            max_new = self.rng.randrange(4 * PAGE_SIZE, 8 * PAGE_SIZE)
        else:
            shared = self.rng.choice([0, PAGE_SIZE // 2, PAGE_SIZE, 2 * PAGE_SIZE + 3,
                                      self.rng.randrange(1, 6 * PAGE_SIZE)])
            tail = self.rng.randrange(1, 3 * PAGE_SIZE)
            max_new = self.rng.randrange(1, 2 * PAGE_SIZE + 4)
        tokens = doc[:shared] + [self.rng.randrange(1, 1000) for _ in range(tail)]
        sp = SamplingParams(temperature=0, max_new_tokens=max_new, ignore_eos=True)
        sp.normalize(None)
        req = Req(rid=self.next_rid, origin_input_text="",
                  origin_input_ids=array("q", tokens), sampling_params=sp)
        self.next_rid += 1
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
        return SpeculativeAlgorithm.from_string("EAGLE" if SPEC else None)

    def kv_budget_ok(self, extra_tokens: int, batch_tokens: int, batch_reqs: int) -> bool:
        # Stand-in for PrefillAdder's token budget: the extend fits next to
        # the batch's earlier ones, with a page each for alloc_extend's
        # over-estimate; the running requests' growth is left to
        # update_running_batch's retraction.
        reserve = (batch_reqs + 2) * PAGE_SIZE
        available = self.allocator.available_size() + self.tree.full_evictable_size()
        return available >= batch_tokens + extra_tokens + reserve

    # Scheduler.get_next_batch_to_run: stash the chunked request, merge the
    # last prefill batch into the running batch, then a prefill batch if one
    # is admitted, else the running batch's next decode step.
    def next_batch(self) -> dict | None:
        req = self.chunked
        if req is not None and self.rng.random() < ABORT_PROB:
            # process_pending_chunked_abort
            key = self.key(req, req.kv.kv_committed_len)
            self.retirer.abort(req)
            self.released.add(req.rid)
            self.record({"op": "release", "rid": req.rid, "key": key, "insert": False}, {},
                        [req])
            self.chunked = None
            self.stats["chunk_aborts"] += 1
            req = None
        if req is not None and req.extend_end > req.prefix_len:
            # stash_chunked_request
            checkpoint_kv_cache(req, self.tree)
            self.record({"op": "cache_unfinished", "rid": req.rid,
                         "key": self.key(req, req.extend_end)}, {}, [req])
        if self.last_extend is not None:
            # filter_batch(chunked_req_to_exclude) + merge_batch
            for req in self.last_extend["reqs"]:
                if (req is not self.last_extend["chunked"] and not req.finished()
                        and req.rid not in self.released):
                    self.running.append(req)
            self.last_extend = None
        # abort_request on a running request: request_finish, so it finishes
        # with its next result.
        live = [r for r in self.running if not r.finished() and r.to_finish is None]
        if live and self.rng.random() < ABORT_PROB:
            self.rng.choice(live).request_finish(FINISH_ABORT())
            self.stats["aborts"] += 1
        if self.chunked is not None or (self.waiting and self.rng.random() < 0.5):
            batch = self.prefill_batch()
            if batch is not None:
                self.last_extend = batch
                return batch
        # update_running_batch: filter_batch drops finished requests, then
        # the memory check (and retraction).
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
        op = {"op": "update_running_batch", "forced": forced,
              "rows": [{"rid": r.rid, "origin": len(r.origin_input_ids),
                        "output": len(r.output_ids), "max_new": r.sampling_params.max_new_tokens,
                        "committed": int(r.kv.kv_committed_len),
                        "allocated": int(r.kv.kv_allocated_len)} for r in batch.reqs]}
        self.stats["retract_checks"] += 1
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
            self.stats["retractions"] += 1
            self.stats["forced_retractions"] += fits
            self.stats["natural_retractions"] += not fits
            self.stats["retracted"] += len(retracted)
            self.stats["retract_aborts"] += len(to_abort)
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
            room = self.allocator.available_size() + self.tree.full_evictable_size() - 2 * PAGE_SIZE
            if new_len > room:
                new_len = max(0, (prefix + room) // PAGE_SIZE * PAGE_SIZE - prefix)
            if new_len == 0:
                return None
            req.extend_end = prefix + new_len
            rem -= new_len
            can_run.append(req)
            self.chunked = None if new_len == remaining else req

        mamba_allocator = self.allocator.state_slots
        if self.waiting and rem > 0:
            mamba_allocator.alloc_group_begin(len(self.waiting))
            self.record({"op": "admit_begin", "waiting": len(self.waiting)}, {}, [])
            admitted = []
            for req in self.waiting:
                if len(self.running) + len(can_run) >= MAX_RUNNING or rem <= 0:
                    break
                limit = req._compute_max_prefix_len(len(self.key(req)))
                req.init_next_round_input(self.tree)
                self.record({"op": "match", "rid": req.rid, "key": self.key(req),
                             "limit": limit},
                            {"prefix": req.prefix_len,
                             "branch": req.mamba_branching_seqlen,
                             "cow": -1 if req.kv.mamba_cow_src_index is None
                             else int(req.kv.mamba_cow_src_index)}, [req])
                prefix = req.prefix_len
                self.stats["hits"] += prefix > 0
                self.stats["cow"] += req.kv.mamba_cow_src_index is not None
                self.stats["branching"] += req.mamba_branching_seqlen is not None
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
                    # Scheduler._drop_unadmitted_match
                    req.kv.mamba_cow_src_index = None
                    req.kv.mamba_needs_clear = False
                    if req.kv.holds_mamba and req.session is None:
                        kv_storage_of(self.req_to_token_pool,
                                      self.allocator).release_state_slot(req)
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
                req.lock = self.tree.lock(req.last_node)
                self.record({"op": "admit", "rid": req.rid}, {}, [req])
                can_run.append(req)
                admitted.append(req)
            mamba_allocator.alloc_group_end()
            self.record({"op": "admit_end"}, {}, [])
            self.waiting = [r for r in self.waiting if r not in admitted]
        if not can_run:
            return None

        batch = self.make_batch(can_run)
        batch.prepare_for_extend()
        out = ints(batch.out_cache_loc)
        rows, offset = [], 0
        for req in can_run:
            length = req.extend_len
            rows.append(out[offset: offset + length])
            offset += length
        cow = []
        if batch.mamba_cow_src_indices is not None:
            cow = [[s, d] for s, d in zip(ints(batch.mamba_cow_src_indices),
                                          ints(batch.mamba_cow_dst_indices))]
        clear = [] if batch.mamba_clear_indices is None else ints(batch.mamba_clear_indices)
        self.stats["tracked"] += sum(1 for s in ints(batch.mamba_track_seqlens) if s >= 0)
        self.record({"op": "extend",
                     "rows": [{"rid": r.rid, "prefix": r.prefix_len,
                               "extend": r.extend_len} for r in can_run]},
                    {"out": rows, "track_seqlens": ints(batch.mamba_track_seqlens),
                     "track_slots": ints(batch.mamba_track_indices),
                     "cow": cow, "clear": clear}, can_run)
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
        return batch

    def decode_batch(self) -> dict:
        batch = self.running_batch()
        batch.prepare_for_decode()
        self.batch_id += 1
        self.record({"op": "decode", "batch": self.batch_id, "rids": [r.rid for r in batch.reqs]},
                    {"out": ints(batch.out_cache_loc),
                     "track_mask": [bool(m) for m in batch.mamba_track_mask_cpu],
                     "track_slots": ints(batch.mamba_track_indices)}, batch.reqs)
        return {"kind": "decode", "batch": batch, "id": self.batch_id}

    def verify_batch(self) -> dict:
        batch = self.running_batch()
        # prepare_for_decode -> eagle_prepare_for_decode: allocate ahead.
        batch.prepare_for_decode()
        self.batch_id += 1
        result = {}
        if not self.overlap:
            # Positions of the verify step (under overlap they depend on the
            # previous step's accepted lengths, known on the device only).
            out = []
            for req in batch.reqs:
                start = int(req.kv.kv_committed_len)
                row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
                out.append(ints(row[start: start + DRAFT_TOKENS]))
            result = {"out": out}
        self.record({"op": "verify", "batch": self.batch_id, "rids": [r.rid for r in batch.reqs],
                     "draft_tokens": DRAFT_TOKENS}, result, batch.reqs)
        return {"kind": "verify", "batch": batch, "id": self.batch_id}

    # ------------------------------------------------------- result processing

    def process(self, launched: dict) -> None:
        getattr(self, f"process_{launched['kind']}")(launched)

    def process_extend(self, launched: dict) -> None:
        # process_batch_result_prefill
        self.allocator.free_group_begin()
        self.record({"op": "free_group_begin"}, {}, [])
        for req in launched["reqs"]:
            # A middle chunk, or (under overlap) a request retracted or
            # released since the batch launched.
            if (req is launched["chunked"] or req.is_retracted or req.rid in self.released
                    or req.finished()):
                continue
            req.output_ids.append(self.rng.randrange(1, 1000))
            req.update_finish_state()
            if req.finished():
                key = self.key(req, req.kv.kv_committed_len)
                self.retirer.release(req, checkpoint=True)
                self.released.add(req.rid)
                self.record({"op": "release", "rid": req.rid, "key": key, "insert": True},
                            {}, [req])
            else:
                checkpoint_kv_cache(req, self.tree)
                self.record({"op": "cache_unfinished", "rid": req.rid,
                             "key": self.key(req, req.extend_end)}, {}, [req])
        self.allocator.free_group_end()
        self.record({"op": "free_group_end"}, {}, [])

    def process_decode(self, launched: dict) -> None:
        # process_batch_result_decode
        batch = launched["batch"]
        self.allocator.free_group_begin()
        self.record({"op": "free_group_begin"}, {}, [])
        result = SimpleNamespace(num_correct_drafts_per_req_cpu=None, grammar_retained_tokens=None, num_non_draft_tokens_per_req=1)
        for i, req in enumerate(batch.reqs):
            if self.overlap and (req.finished() or req.is_retracted):
                continue
            req.output_ids.append(self.rng.randrange(1, 1000))
            req.update_finish_state(1)
            finished = req.finished()
            key = self.key(req, req.kv.kv_committed_len)
            self.processor._handle_finish_state_updated_req(req, batch, result, i, None)
            if finished:
                self.released.add(req.rid)
            self.record({"op": "decode_result", "batch": launched["id"], "rid": req.rid,
                         "index": i, "finished": finished, "key": key}, {}, [req])
        self.allocator.free_group_end()
        self.record({"op": "free_group_end"}, {}, [])

    def process_verify(self, launched: dict) -> None:
        # process_batch_result_decode (spec): _resolve_spec_v2_tokens commits
        # the accepted run of unfinished rows, then each row's finish / track
        # / release.
        batch = launched["batch"]
        accept = [self.rng.randint(1, DRAFT_TOKENS) for _ in batch.reqs]
        result = SimpleNamespace(num_correct_drafts_per_req_cpu=[a - 1 for a in accept], grammar_retained_tokens=None, num_non_draft_tokens_per_req=1)
        for req, a in zip(batch.reqs, accept):
            if not req.finished() and not req.is_retracted:
                req.kv.commit_decode(a)
        self.allocator.free_group_begin()
        self.record({"op": "free_group_begin"}, {}, [])
        for i, req in enumerate(batch.reqs):
            if self.overlap and (req.finished() or req.is_retracted):
                continue
            req.output_ids.extend(self.rng.randrange(1, 1000) for _ in range(accept[i]))
            req.update_finish_state(accept[i])
            finished = req.finished()
            key = self.key(req, req.kv.kv_committed_len)
            self.processor._handle_finish_state_updated_req(req, batch, result, i, None)
            if finished:
                self.released.add(req.rid)
            self.record({"op": "verify_result", "batch": launched["id"], "rid": req.rid,
                         "index": i, "accept": accept[i], "finished": finished, "key": key},
                        {}, [req])
        self.allocator.free_group_end()
        self.record({"op": "free_group_end"}, {}, [])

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


def parse_seeds(text):
    if "-" in text:
        first, last = text.split("-")
        return list(range(int(first), int(last) + 1))
    return [int(s) for s in text.split(",")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--kv-pages", type=int, default=48)
    parser.add_argument("--mamba-slots", type=int, default=24)
    parser.add_argument("--chunk-pages", type=int, default=4)
    parser.add_argument("--overlap", action="store_true",
                        help="overlap scheduling (event_loop_overlap order)")
    parser.add_argument("--spec", action="store_true",
                        help="EAGLE speculative decoding (parsed before import)")
    parser.add_argument("--pressure", action="store_true",
                        help="requests that outgrow the KV pool (parsed before import)")
    parser.add_argument("--checkpoints-level", type=int, choices=[2, 3], default=3,
                        help="hybrid_cache_checkpoints_level (parsed before import)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for seed in parse_seeds(args.seeds):
        harness = Harness(seed, args.rounds, args.kv_pages, args.mamba_slots, args.chunk_pages,
                          args.overlap)
        harness.run()
        with open(os.path.join(args.out, f"ops_{seed}.json"), "w") as f:
            json.dump({"config": harness.config, "ops": harness.ops}, f)
        with open(os.path.join(args.out, f"upstream_{seed}.jsonl"), "w") as f:
            f.write("\n".join(harness.trace) + "\n")
        with open(os.path.join(args.out, f"stats_{seed}.json"), "w") as f:
            json.dump(harness.stats, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
