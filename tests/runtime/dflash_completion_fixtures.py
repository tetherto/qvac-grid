"""Upstream's unchanged post-target forward statements, with real context/cache writes.

Target logits/captures and recurrent backend are explicit fixture boundaries.
The source body owns adjustment, acceptance, publication and capture consumption.
"""
import ast
import hashlib
from types import MethodType, SimpleNamespace as NS


def write_completion_fixture(root, model, target, positions, values, version, torch):
    from dflash_context_fixtures import make_worker
    from sglang.kernels.ops.speculative.dflash import (
        _compute_dflash_accept_bonus_triton_unchecked, compute_dflash_correct_drafts_and_bonus)
    from sglang.kernels.ops.speculative.dspark.dspark_accept import accept_sampling
    assert hashlib.sha256((root / "kernels/ops/speculative/dspark/dspark_accept.py").read_bytes()).hexdigest() == "b5902cc33d0ef04797070d534cacd00355ca52a8522fa939b6cf273c82a3258d"
    worker, caches = make_worker(root, model, torch)
    scope = dict(torch=torch, SIMULATE_ACC_LEN=0,
        _compute_dflash_accept_bonus_triton_unchecked=_compute_dflash_accept_bonus_triton_unchecked,
        compute_dflash_correct_drafts_and_bonus=compute_dflash_correct_drafts_and_bonus,
        SpecTpSyncSite=NS(DFLASH_ACCEPT_GREEDY="greedy", DFLASH_SELECTOR="selector"),
        accept_sampling=accept_sampling,
        logger=NS(warning=lambda *a: None), mamba_track_grid=lambda p: p,
        SpeculativeSamplingMaskCapture=NS(from_logits=lambda *a, **kw: None),
        IdSpaceKind=NS(SLIDING_WINDOW="window"), GenerationBatchResult=lambda **kw: NS(**kw),
        DFlashDraftInputV2=lambda **kw: NS(**kw))
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    def execute(path, nodes):
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
                     str(path), "exec"), scope)
    path = root / "srt/speculative/dflash_worker_v2.py"  # hash checked by make_worker
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    names = {"_ensure_accept_bonus_buffers", "_next_accept_bonus_buffers", "_accept_block",
             "_update_target_mamba_state_after_verify", "_make_next_draft_input_decode",
             "_selector_sampling_accept"}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
               n.name in {"_commit_accept", "_is_all_greedy"}]
    assert len(methods) == len(names) and len(helpers) == 2
    execute(path, helpers + methods)
    for name in names: setattr(worker, name, MethodType(scope[name], worker))
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward_batch_generation")
    start = next(i for i, n in enumerate(forward.body) if isinstance(n, ast.If) and
                 ast.unparse(n.test) == "sampling_info is not None and target_predict is None")
    # Only supply locals established by the earlier target-forward phase. All
    # subsequent production statements (including the result) execute unchanged.
    fn = ast.parse("def finish(self, batch, logits_output, sampling_info, target_predict, grammar_mask, draft_tokens, draft_input, prefix_lens, bs, block_size, seq_lens_pre_verify, on_publish, ring_block_locs, iteration_ids, verify_out_cache_loc_2d, positions, can_run_cuda_graph, target_out): pass").body[0]
    fn.body = forward.body[start:]
    execute(path, [fn])
    path = root / "srt/speculative/draft_worker_common.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "7550502868a297eb670e33d80bd1fe7ca176f6b50d3404372eb0eb9bc21ad683"
    execute(path, [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "make_draft_input_v2"])
    path = root / "srt/speculative/dflash_utils.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "296c47d4ba6a769535767ba2aad94c558419583aa8be0f3c85db88457816c3fb"
    scope["apply_custom_logit_processor"] = lambda x, info, num_tokens_in_batch: info.custom(x, num_tokens_in_batch)
    execute(path, [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "apply_dflash_verify_logits_adjustments"])
    sampled = version >= 9
    mode = (version // 3) % 3
    bs, block, vocab = target.shape[0] // 8, 8, 97
    events = []
    candidates = torch.randint(0, vocab, (bs, block), dtype=torch.int64)
    predict = candidates.roll(-1, 1).clone()
    for row in range(bs):
        mismatch = (row + version * 3) % block
        predict[row, mismatch] = (predict[row, mismatch] + 1) % vocab
    logits = torch.zeros(bs * block, vocab, dtype=torch.float32)
    logits.scatter_(1, predict.reshape(-1, 1), 3.)
    prefix = torch.arange(bs, dtype=torch.int64) + 5 + version
    locations = torch.randperm(128)[:bs * block] + 1
    bias = torch.randn(bs, vocab, dtype=torch.float32) * .1
    class Info(NS):
        def __len__(self): return bs
    def custom(x, repeat):
        assert repeat == block
        events.append(1); x.mul_(.75).add_(.3)
    temperatures = torch.linspace(.3, 1.7, bs, dtype=torch.float32)[:, None]
    info = Info(is_all_greedy=not sampled, has_custom_logit_processor=True, custom=custom,
        acc_linear_penalties=None, logit_bias=bias, grammar_mask=None, penalizer_orchestrator=None,
        temperatures=temperatures, need_top_k_sampling=False, need_top_p_sampling=False)
    def mask(x):
        events.append(2); x[::2, 0] = float("-inf")
    def sync(site, ids):
        assert site == ("selector" if sampled and mode != 1 else "greedy"); events.append(3)
    def recurrent(**kw):
        events.append(4)
        values["done_last"] = kw["last_correct_step_indices"].clone()
        if kw["mamba_steps_to_track"] is not None:
            values["done_track"] = kw["mamba_steps_to_track"].clone()
    def publish(lengths):
        events.append(5); values["done_published"] = lengths.clone()
        assert all(torch.all(c.k == .5) and torch.all(c.v == -.5) for c in caches)
    worker._need_mamba_verify_commit = mode != 0
    worker.target_worker.model_runner.attn_backend = NS(update_mamba_state_after_mtp_verify=recurrent)
    worker.target_worker.model_runner.model = None
    worker._accept_bonus_buffer_cap = worker._accept_bonus_buffer_slot = 0
    worker._accept_len_buf = worker._selector_sample = None
    worker._draft_probs_buf = None
    worker._block_verification = mode == 2
    if sampled:
        ids = (candidates[:, 1:, None] + torch.arange(5)) % vocab
        q = torch.rand(bs, block - 1, 5, dtype=torch.float32).softmax(-1)
        worker._selector_sample = (ids, q)
        values.update(done_ids=ids, done_q=q, done_temperatures=temperatures,
                      done_seed=torch.tensor([4900 + version], dtype=torch.int64))
    worker._use_triton_accept_bonus = True
    worker._tp_sync = NS(sync=sync)
    worker._draft_write_ids = lambda plan, kind=None: None if kind else locations
    batch = NS(hisparse_coordinator=None, return_logprob=False,
        mamba_track_indices=torch.arange(bs, dtype=torch.int64) if mode == 2 else None,
        tree_cache=NS(page_size=8), req_pool_indices=torch.arange(bs, dtype=torch.int64))
    output = NS(next_token_logits=logits.clone(), hidden_states=target.clone())
    values.update(done_candidates=candidates, done_predict=predict, done_logits=logits,
                  done_prefix=prefix, done_locations=locations, done_bias=bias,
                  done_target=target, done_fused=torch.tensor([worker._use_fused_kv_materialize], dtype=torch.int64))
    with torch.random.fork_rng(devices=[0]):
        torch.cuda.manual_seed(4900 + version)
        result = scope["finish"](worker, batch, output, info, predict if mode == 1 else None,
            NS(apply=mask) if mode == 2 else None, candidates, None, prefix, bs, block,
            prefix.clone(), publish, None, None, locations.view(bs, block), positions, True,
            NS(routed_experts_output=None, indexer_topk_output=None, kv_weight_version_record=None))
        if sampled:
            values["done_next_uniforms"] = torch.rand(7, dtype=torch.float32)
    assert result.logits_output.hidden_states is None
    values.update(done_tokens=result.next_token_ids, done_commit=result.accept_lens,
                  done_lengths=result.new_seq_lens, done_bonus=result.next_draft_input.bonus_tokens,
                  done_adjusted=output.next_token_logits,
                  done_events=torch.tensor(events, dtype=torch.int64))
    for i, cache in enumerate(caches):
        values[f"done_k.{i}"] = cache.k.clone(); values[f"done_v.{i}"] = cache.v.clone()
