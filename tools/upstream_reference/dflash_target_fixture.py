"""Capture real SGLang DFlash target-verify inputs/outputs for native replay.

Run with the reference venv's Python and explicit Engine arguments in
--server-args. This is an intrusive correctness fixture, never a performance
measurement. Tensor copies preserve the unmodified target forward and snapshot
kernels. Files use logical request order so native replay can own its own
physical slots.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def install_capture():
    import faulthandler
    import torch
    from safetensors.torch import save_file
    from sglang.srt.model_executor.model_runner import ModelRunner

    # Capture may trigger a cold compiler path. Dump the scheduler's own stack
    # before its watchdog fires; do not change the watchdog or the scheduler's
    # execution.
    trace_interval = int(os.environ.get("QVAC_GRID_DFLASH_TRACE_STALLS", "0"))
    if trace_interval:
        faulthandler.dump_traceback_later(trace_interval, repeat=True)

    destination = Path(os.environ["QVAC_GRID_DFLASH_TARGET_FIXTURE"])
    original = ModelRunner.forward
    rounds = int(os.environ.get("QVAC_GRID_DFLASH_CAPTURE_ROUNDS", "1"))
    captured = {1: 0, 8: 0}
    active_destination = destination

    def save(path, tensors):
        save_file({name: value.detach().cpu().contiguous().clone()
                   for name, value in tensors.items() if value is not None}, str(path))

    def forward(self, forward_batch, *args, **kwargs):
        startup = destination / ("draft-pool.json" if self.is_draft_worker else "target-pool.json")
        if not startup.exists():
            startup.write_text(json.dumps(dict(
                max_total_num_tokens=int(self.max_total_num_tokens),
                request_rows=int(self.req_to_token_pool.req_to_token.shape[0]),
                request_context=int(self.req_to_token_pool.req_to_token.shape[1]),
                allocated_bytes=int(torch.cuda.memory_allocated()),
                reserved_bytes=int(torch.cuda.memory_reserved()),
            ), indent=2) + "\n")
        batch = forward_batch
        bs = batch.batch_size
        case = active_destination / f"c{bs}"
        draft_case = active_destination / f"draft-c{bs}"
        prefill_case = destination / f"prefill-c{bs}"
        if (os.environ.get("QVAC_GRID_DFLASH_CAPTURE_PREFILL") == "1"
                and not self.is_draft_worker and batch.forward_mode.is_extend()
                and bs in (1, 8) and not prefill_case.exists()):
            if any(batch.extend_prefix_lens_cpu):
                raise RuntimeError("prompt-to-decode fixture requires a fresh prefix")
            prefill_case.mkdir(parents=True)
            (prefill_case / "metadata.json").write_text(json.dumps(dict(
                extend_lens=batch.extend_seq_lens_cpu,
                prefix_lens=batch.extend_prefix_lens_cpu), indent=2) + "\n")
            save(prefill_case / "input.safetensors", dict(
                input_ids=batch.input_ids, positions=batch.positions,
                mrope_positions=batch.mrope_positions, seq_lens=batch.seq_lens))
            result = original(self, batch, *args, **kwargs)
            save(prefill_case / "output.safetensors", dict(
                logits=result.logits_output.next_token_logits,
                hidden=result.logits_output.hidden_states))
            (prefill_case / "complete").write_text("complete\n")
            return result
        if captured.get(bs, rounds) >= rounds:
            return original(self, batch, *args, **kwargs)
        if (os.environ.get("QVAC_GRID_DFLASH_CAPTURE_DRAFT") == "1"
                and self.is_draft_worker and batch.forward_mode.is_target_verify()
                and bs in (1, 8) and not draft_case.exists() and not case.exists()):
            draft_case.mkdir(parents=True)
            prefix = batch.seq_lens.long()
            width = batch.input_ids.numel() // bs
            table = self.req_to_token_pool.req_to_token[batch.req_pool_indices.long()]
            before = torch.cat([table[i, :int(n)] for i, n in enumerate(prefix)])
            after = torch.cat([table[i, :int(n) + width] for i, n in enumerate(prefix)])
            layers = list(range(len(self.model.layers)))
            (draft_case / "metadata.json").write_text(json.dumps(dict(
                batch_size=bs, block_size=width, layers=layers), indent=2) + "\n")
            save(draft_case / "input.safetensors", dict(
                input_ids=batch.input_ids, positions=batch.positions,
                input_embeds=batch.input_embeds, prefix_lens=prefix))
            for layer in layers:
                save(draft_case / f"kv-{layer}-before.safetensors", dict(
                    key=self.token_to_kv_pool.get_key_buffer(layer)[before.long()],
                    value=self.token_to_kv_pool.get_value_buffer(layer)[before.long()]))
            result = original(self, batch, *args, **kwargs)
            save(draft_case / "output.safetensors", dict(hidden=result.logits_output.hidden_states))
            for layer in layers:
                save(draft_case / f"kv-{layer}-after.safetensors", dict(
                    key=self.token_to_kv_pool.get_key_buffer(layer)[after.long()],
                    value=self.token_to_kv_pool.get_value_buffer(layer)[after.long()]))
            (draft_case / "complete").write_text("complete\n")
            return result
        if (self.is_draft_worker or not batch.forward_mode.is_target_verify()
                or bs not in (1, 8) or case.exists()):
            return original(self, batch, *args, **kwargs)
        case.mkdir(parents=True)
        width = batch.spec_info.draft_token_num
        requests = batch.req_pool_indices
        state_pool = self.req_to_token_pool.mamba_pool
        state = state_pool.mamba_cache
        working = self.req_to_token_pool.get_mamba_indices(requests).long()
        full_layers = sorted(self.token_to_kv_pool.full_attention_layer_id_mapping)
        prefix = batch.seq_lens.long()
        table = self.req_to_token_pool.req_to_token[requests.long()]
        locations = torch.cat([table[i, :int(n) + width] for i, n in enumerate(prefix)])
        prefix_locations = torch.cat([table[i, :int(n)] for i, n in enumerate(prefix)])
        metadata = dict(batch_size=bs, block_size=width,
                        full_layers=full_layers, state_layers=state_pool.mamba_layer_ids,
                        capture_layers=self.spec_aux_config.dflash_target_layer_ids)
        (case / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        save(case / "input.safetensors", dict(input_ids=batch.input_ids,
             positions=batch.positions, mrope_positions=batch.mrope_positions,
             prefix_lens=prefix, req_pool_indices=requests,
             out_cache_loc=batch.out_cache_loc))
        for i, layer in enumerate(state_pool.mamba_layer_ids):
            save(case / f"state-{layer}-before.safetensors", dict(
                conv=state.conv[0][i, working], temporal=state.temporal[i, working]))
        for layer in full_layers:
            save(case / f"kv-{layer}-before.safetensors", dict(
                key=self.token_to_kv_pool.get_key_buffer(layer)[prefix_locations.long()],
                value=self.token_to_kv_pool.get_value_buffer(layer)[prefix_locations.long()]))
        result = original(self, batch, *args, **kwargs)
        logits = result.logits_output.next_token_logits
        if not isinstance(logits, torch.Tensor):
            raise RuntimeError("fixture requires materialized TP1 target logits")
        save(case / "output.safetensors", dict(logits=logits,
             hidden=result.logits_output.hidden_states, tokens=logits.argmax(-1)))
        for i, layer in enumerate(state_pool.mamba_layer_ids):
            save(case / f"state-{layer}-after.safetensors", dict(
                conv=state.conv[0][i, working], temporal=state.temporal[i, working],
                intermediate_ssm=state.intermediate_ssm[i, :bs, :width],
                intermediate_conv=state.intermediate_conv_window[0][i, :bs, :width]))
        for layer in full_layers:
            save(case / f"kv-{layer}-after.safetensors", dict(
                key=self.token_to_kv_pool.get_key_buffer(layer)[locations.long()],
                value=self.token_to_kv_pool.get_value_buffer(layer)[locations.long()]))
        (case / "complete").write_text("complete\n")
        return result

    ModelRunner.forward = forward

    if os.environ.get("QVAC_GRID_DFLASH_CAPTURE_COMPLETION") == "1":
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        original_generation = DFlashWorkerV2.forward_batch_generation
        original_accept = DFlashWorkerV2._accept_block
        sampled_capture = False

        def accept(self, **kwargs):
            if sampled_capture:
                if self._selector_sample is None:
                    raise RuntimeError("sampled fixture requires selector sparse q")
                torch.cuda.manual_seed(2903 + kwargs["bs"])
            return original_accept(self, **kwargs)

        DFlashWorkerV2._accept_block = accept

        def generation(self, batch, on_publish=None, **kwargs):
            nonlocal active_destination, sampled_capture
            bs = batch.batch_size()
            index = captured.get(bs, rounds)
            root = destination if index == 0 else destination / f"round-{index}"
            case = root / f"c{bs}"
            capture = (batch.forward_mode.is_decode() and bs in (1, 8)
                       and index < rounds and not case.exists())
            if not capture:
                return original_generation(self, batch, on_publish=on_publish, **kwargs)
            requests = batch.req_pool_indices.clone()
            prefix = batch.seq_lens.long().clone()
            published = []

            def publish(lengths):
                published.append(lengths.clone())
                if on_publish is not None:
                    on_publish(lengths)

            sampled_capture = os.environ.get("QVAC_GRID_DFLASH_CAPTURE_SAMPLED") == "1"
            if sampled_capture:
                if batch.sampling_info.is_all_greedy:
                    raise RuntimeError("sampled capture received a greedy batch")
                root.mkdir(parents=True, exist_ok=True)
                torch.cuda.manual_seed(1729 + bs)
                (root / f"sampling-c{bs}.json").write_text(json.dumps(dict(
                    proposal_seed=1729 + bs, accept_seed=2903 + bs,
                    temperatures=batch.sampling_info.temperatures.flatten().tolist(),
                    top_ks=batch.sampling_info.top_ks.flatten().tolist(),
                    top_ps=batch.sampling_info.top_ps.flatten().tolist(),
                    need_top_k=batch.sampling_info.need_top_k_sampling,
                    need_top_p=batch.sampling_info.need_top_p_sampling,
                    max_top_k=batch.spec_info.max_top_k,
                    uniform_top_k_value=batch.spec_info.uniform_top_k_value,
                    block_verification=self._block_verification)) + "\n")
            active_destination = root
            try:
                result = original_generation(self, batch, on_publish=publish, **kwargs)
            finally:
                active_destination = destination
                sampled_capture = False
            if not (case / "complete").is_file() or len(published) != 1:
                raise RuntimeError("completion fixture requires one matching target forward/publication")
            target = self.target_worker.model_runner
            state_pool = target.req_to_token_pool.mamba_pool
            state = state_pool.mamba_cache
            working = target.req_to_token_pool.get_mamba_indices(requests).long()
            table = target.req_to_token_pool.req_to_token[requests.long()]
            locations = torch.cat([table[i, :int(n) + self.block_size]
                                   for i, n in enumerate(prefix)]).long()
            next_input = result.next_draft_input
            if result.logits_output.hidden_states is not None:
                raise RuntimeError("T retained captures after completion")
            save(case / "completion.safetensors", dict(
                tokens=result.next_token_ids, commit_lens=result.accept_lens,
                bonus=next_input.bonus_tokens, new_seq_lens=result.new_seq_lens,
                next_seq_lens=next_input.new_seq_lens, published=published[0]))
            for i, layer in enumerate(state_pool.mamba_layer_ids):
                save(case / f"state-{layer}-committed.safetensors", dict(
                    conv=state.conv[0][i, working], temporal=state.temporal[i, working]))
            draft = self.draft_model_runner
            for layer in range(len(draft.model.layers)):
                save(case / f"draft-kv-{layer}-committed.safetensors", dict(
                    key=draft.token_to_kv_pool.get_key_buffer(layer)[locations],
                    value=draft.token_to_kv_pool.get_value_buffer(layer)[locations]))
            (case / "completion-complete").write_text("complete\n")
            captured[bs] += 1
            return result

        DFlashWorkerV2.forward_batch_generation = generation


# multiprocessing spawn imports this module in the scheduler process. Patch
# there as well as in the parent; never modify the installed checkout.
if os.environ.get("QVAC_GRID_DFLASH_TARGET_FIXTURE"):
    install_capture()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-args", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--with-draft", action="store_true",
                        help="also capture the corresponding real draft forwards")
    parser.add_argument("--with-completion", action="store_true",
                        help="also capture acceptance, recurrent commit and draft context writes")
    parser.add_argument("--with-prefill", action="store_true",
                        help="capture prompt forward and full first decode for continuous replay")
    parser.add_argument("--rounds", type=int, default=1,
                        help="consecutive decode rounds; requires --with-prefill or --sampled-generation")
    parser.add_argument("--sampled-generation", action="store_true",
                        help="capture sampled decode with seeded proposal/accept boundaries")
    parser.add_argument("--top-k", type=int, default=-1, help="sampled fixture top-k")
    parser.add_argument("--top-p", type=float, default=1.0, help="sampled fixture top-p")
    parser.add_argument("--trace-stalls", type=int, default=0, metavar="SECONDS",
                        help="periodically dump Python stacks during capture (0 disables)")
    args = parser.parse_args()
    if args.trace_stalls < 0:
        parser.error("--trace-stalls must be nonnegative")
    if args.trace_stalls:
        os.environ["QVAC_GRID_DFLASH_TRACE_STALLS"] = str(args.trace_stalls)
    if not args.sampled_generation and (args.top_k != -1 or args.top_p != 1.0):
        parser.error("filtering requires --sampled-generation")
    if args.sampled_generation:
        if args.with_prefill:
            raise ValueError("sampled generation starts from a restored prefix")
        args.with_completion = True
    if args.rounds < 1 or (args.rounds > 1 and not (args.with_prefill or args.sampled_generation)):
        raise ValueError("positive --rounds required; multiple rounds require prefill or sampled generation")
    if args.with_prefill:
        args.with_completion = True
    options = json.loads(args.server_args.read_text())
    if options.get("speculative_algorithm") != "DFLASH" or options.get("tp_size", 1) != 1:
        raise ValueError("fixture requires explicit DFLASH and TP1")
    if not (options.get("disable_prefill_cuda_graph") and options.get("disable_decode_cuda_graph")):
        raise ValueError("fixture requires both per-phase CUDA graphs disabled")
    if args.output.exists():
        raise FileExistsError("use a fresh output directory to preserve prior fixtures")
    args.output.mkdir(parents=True)
    hashes = {}
    for path in ("model_executor/model_runner.py", "speculative/dflash_worker_v2.py",
                 "models/qwen3_5.py", "models/qwen3_5_text.py",
                 "layers/attention/linear/gdn_backend.py", "models/dflash.py",
                 "layers/vocab_parallel_embedding.py",
                 "layers/attention/flashattention_backend.py"):
        source = args.source / "python/sglang/srt" / path
        hashes[path] = hashlib.sha256(source.read_bytes()).hexdigest()
    (args.output / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (args.output / "server-args.json").write_text(json.dumps(options, indent=2) + "\n")
    os.environ["QVAC_GRID_DFLASH_TARGET_FIXTURE"] = str(args.output.resolve())
    if args.with_draft or args.with_completion:
        os.environ["QVAC_GRID_DFLASH_CAPTURE_DRAFT"] = "1"
    if args.with_completion:
        os.environ["QVAC_GRID_DFLASH_CAPTURE_COMPLETION"] = "1"
    if args.sampled_generation:
        os.environ["QVAC_GRID_DFLASH_CAPTURE_SAMPLED"] = "1"
    if args.with_prefill:
        os.environ["QVAC_GRID_DFLASH_CAPTURE_PREFILL"] = "1"
    os.environ["QVAC_GRID_DFLASH_CAPTURE_ROUNDS"] = str(args.rounds)
    (args.output / "rounds.json").write_text(json.dumps(dict(rounds=args.rounds)) + "\n")
    install_capture()
    import sglang as sgl
    engine = sgl.Engine(**options)
    try:
        width = options.get("speculative_num_draft_tokens", options.get("speculative_dflash_block_size", 16))
        sampling = dict(temperature=0.7 if args.sampled_generation else 0, top_k=args.top_k, top_p=args.top_p, max_new_tokens=max(24, args.rounds * width + 1), ignore_eos=True)
        # Token IDs, lengths and fixed batch membership are recorded verbatim.
        # Text/tokenizer behavior is outside this target-forward fixture.
        prompts = [[1 + ((i * 37 + row * 101) % 10000) for i in range(32 + row)]
                   for row in range(8)]
        result = engine.generate(input_ids=prompts[:1], sampling_params=sampling)
        (args.output / "c1-response.json").write_text(json.dumps(result, indent=2) + "\n")
        result = engine.generate(input_ids=prompts, sampling_params=sampling)
        (args.output / "c8-response.json").write_text(json.dumps(result, indent=2) + "\n")
        for bs in (1, 8):
            if args.with_prefill and not (args.output / f"prefill-c{bs}/complete").is_file():
                raise RuntimeError(f"upstream did not capture the C{bs} prompt forward")
            if not (args.output / f"c{bs}/complete").is_file():
                raise RuntimeError(f"upstream did not execute a complete C{bs} target verify")
            if (args.with_draft or args.with_completion) and not (args.output / f"draft-c{bs}/complete").is_file():
                raise RuntimeError(f"upstream did not execute the matching C{bs} draft")
            if args.with_completion and not (args.output / f"c{bs}/completion-complete").is_file():
                raise RuntimeError(f"upstream did not complete the C{bs} round")
        for index in range(1, args.rounds):
            for bs in (1, 8):
                root = args.output / f"round-{index}"
                for name in (f"c{bs}/complete", f"c{bs}/completion-complete", f"draft-c{bs}/complete"):
                    if not (root / name).is_file():
                        raise RuntimeError(f"missing consecutive round fixture: {root / name}")
    finally:
        engine.shutdown()
    print("T C1/C8 target verify fixtures captured; native comparison pending")


if __name__ == "__main__":
    main()
