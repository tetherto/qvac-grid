"""Unchanged SGLang prefill-completion statements with real context/cache writes.

Target forward/sampling, iteration-ID resolution and async uploads are fixture
boundaries. Positions use the checkout's own compute_position_torch, not a
copied formula.
"""
import ast
import hashlib
from types import MethodType, SimpleNamespace as NS


def write_prefill_fixture(root, model, target, values, version, torch):
    from dflash_context_fixtures import make_worker
    worker, caches = make_worker(root, model, torch)
    scope = dict(torch=torch, SpecTpSyncSite=NS(DFLASH_TARGET="target"),
        IdSpaceKind=NS(SLIDING_WINDOW="window"),
        DFlashDraftInputV2=lambda **kw: NS(**kw),
        async_h2d=lambda x, **kw: torch.tensor(x, **kw))
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    def execute(path, nodes):
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
                     str(path), "exec"), scope)
    path = root / "srt/speculative/dflash_worker_v2.py"  # hash checked by make_worker
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_make_next_draft_input_prefill")
    execute(path, [method]); worker._make_next_draft_input_prefill = MethodType(scope[method.name], worker)
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward_batch_generation")
    branch = next(n for n in forward.body if isinstance(n, ast.If) and
                  ast.unparse(n.test) == "batch.forward_mode.is_extend() or batch.is_extend_in_batch")
    fn = ast.parse("def finish(self, batch, batch_output, on_publish): pass").body[0]
    # Start immediately after target forward. All remaining statements, including
    # iteration-ID consumption, errors and idle early return, are unchanged.
    assert ast.unparse(branch.body[1].targets[0]) == "batch_output"
    fn.body = branch.body[2:]
    execute(path, [fn])
    path = root / "srt/speculative/draft_worker_common.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "7550502868a297eb670e33d80bd1fe7ca176f6b50d3404372eb0eb9bc21ad683"
    execute(path, [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "make_draft_input_v2"])
    path = root / "srt/model_executor/forward_batch_info.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "365011fc591cebe6fbe8e9fc1536bb7f2614f2819536c17ad6dbd49661f30759"
    execute(path, [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "compute_position_torch"])
    scope["compute_position"] = lambda backend, prefix, extend, count: scope["compute_position_torch"](prefix, extend)
    worker.model_runner.prefill_attention_backend_str = "fa3"
    worker.draft_kv_ring = None
    rows, bs = target.shape[0], 8 if target.shape[0] == 64 else 1
    extend = [rows] if bs == 1 else [0, 1, 2, 3, 7, 11, 16, 24]
    extend = extend[version:] + extend[:version] if bs > 1 else extend
    prefix = [((i + version) * 19) % 67 for i in range(bs)]
    ends = torch.tensor([p + n for p, n in zip(prefix, extend)], dtype=torch.int32)
    positions, _ = scope["compute_position_torch"](
        torch.tensor(prefix, dtype=torch.int32), torch.tensor(extend, dtype=torch.int32))
    locations = torch.randperm(128)[:rows] + 1
    locations[0] = 0  # The ordinary cache writer skips the padding slot.
    padded = torch.cat((target, torch.randn(3, target.shape[1])), dim=0)
    ids = torch.randint(0, 97, (bs,), dtype=torch.int64)
    events = []
    def sync(site, x):
        assert site == "target"; events.append(1); x.add_(1)
    def publish(lengths):
        events.append(2); values["pre_published"] = lengths.clone()
        assert all(torch.all(c.k == .5) and torch.all(c.v == -.5) for c in caches)
    worker._tp_sync = NS(sync=sync)
    worker._draft_write_ids = lambda plan, kind=None: None if kind else locations
    batch = NS(forward_mode=NS(is_idle=lambda: False), seq_lens=ends,
               extend_lens=extend, prefix_lens=prefix, out_cache_loc=locations)
    values.update(pre_target=padded, pre_positions=positions, pre_locations=locations,
                  pre_ids=ids.clone(), pre_lengths=ends, pre_extend=torch.tensor(extend, dtype=torch.int32),
                  pre_prefix=torch.tensor(prefix, dtype=torch.int32))
    def output(hidden):
        return NS(iteration_ids=object(), logits_output=NS(hidden_states=hidden), next_token_ids=ids.clone())
    result = scope["finish"](worker, batch, output(padded), publish)
    assert result.iteration_ids is None and result.logits_output.hidden_states is None
    assert result.new_seq_lens is ends and result.next_draft_input.bonus_tokens is result.next_token_ids
    values.update(pre_bonus=result.next_token_ids, pre_next_lengths=result.next_draft_input.new_seq_lens,
                  pre_events=torch.tensor(events, dtype=torch.int64))
    for i, cache in enumerate(caches):
        values[f"pre_k.{i}"] = cache.k.clone(); values[f"pre_v.{i}"] = cache.v.clone()
    # Error ordering includes sync/publication; no partial KV writes may escape.
    rejects = []
    for field in ("hidden", "extend_lens", "prefix_lens", "out_cache_loc"):
        altered = NS(**vars(batch))
        if field != "hidden": setattr(altered, field, None)
        for c in caches: c.k.fill_(.5); c.v.fill_(-.5)
        events.clear()
        try:
            scope["finish"](worker, altered, output(None if field == "hidden" else padded), publish)
            rejects.append(0)
        except RuntimeError:
            rejects.append(1)
        assert events == [1, 2]
        assert all(torch.all(c.k == .5) and torch.all(c.v == -.5) for c in caches)
    values["pre_reject"] = torch.tensor(rejects, dtype=torch.int64)
    # Idle ranks skip malformed/missing extend metadata and retain captures.
    scope["DFlashDraftInputV2"] = NS(create_idle_input=lambda device: NS(
        bonus_tokens=torch.empty(0, dtype=torch.int64, device=device),
        new_seq_lens=torch.empty(0, dtype=torch.int64, device=device)))
    idle = NS(forward_mode=NS(is_idle=lambda: True), seq_lens=ends[:0],
              extend_lens=None, prefix_lens=None, out_cache_loc=None)
    idle_out = output(padded); idle_out.next_token_ids = ids[:0]
    result = scope["finish"](worker, idle, idle_out, None)
    assert result.logits_output.hidden_states is padded and result.next_draft_input.bonus_tokens.numel() == 0
    # Execute the complete dispatcher on idle decode, including absent/wrong
    # draft state. Non-idle target arithmetic is covered by the real Engine
    # fixtures; this branch must never invoke target/draft or cache services.
    class DraftInput(NS):
        @staticmethod
        def create_idle_input(device):
            return DraftInput(bonus_tokens=torch.empty(0, dtype=torch.int64, device=device),
                              new_seq_lens=torch.empty(0, dtype=torch.int64, device=device))
    scope.update(DFlashDraftInputV2=DraftInput, GenerationBatchResult=NS,
                 get_parallel=lambda: NS(attn_dp_enabled=False))
    path = root / "srt/speculative/dflash_worker_v2.py"
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_make_next_draft_input_decode")
    execute(path, [method, forward])
    worker._make_next_draft_input_decode = MethodType(scope[method.name], worker)
    worker._validate_phase1_sampling_support = lambda batch: None
    worker.block_size = 8
    idle = NS(forward_mode=NS(is_extend=lambda: False, is_idle=lambda: True),
              is_extend_in_batch=False, spec_info=None)
    publications = []
    for repeat in range(2):
        previous = idle.spec_info
        result = scope[forward.name](worker, idle, publications.append)
        assert idle.spec_info is not None and (previous is None or idle.spec_info is previous)
        assert result.next_draft_input is not idle.spec_info
        assert result.can_run_cuda_graph is False and result.logits_output is None
        assert result.speculative_num_draft_tokens == 8
        assert result.new_seq_lens is result.next_draft_input.new_seq_lens
    values.update(idle_tokens=result.next_token_ids, idle_accept=result.accept_lens,
                  idle_lengths=result.new_seq_lens)
    idle.spec_info = object()
    try:
        scope[forward.name](worker, idle, publications.append)
        raise AssertionError("T accepted invalid draft state")
    except RuntimeError as error:
        assert str(error) == "DFLASH spec-v2 expected DFlashDraftInputV2 state on the running batch."
    assert len(publications) == 2
