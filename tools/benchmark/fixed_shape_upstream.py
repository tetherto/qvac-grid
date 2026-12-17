#!/usr/bin/env python3
"""Exercise SGLang's production ModelRunner with frozen, explicit batches.

Run inside the recorded environment. The production model runner
owns model/parallel/graph initialization. This adapter only prepares requests
and observes forwards; it does not patch model kernels, graph eligibility or
scheduling. Seed-prefix forwards are outside measured regions. They represent
already resident KV/recurrent state, not a measurement of radix-cache lookup.
"""
import argparse
from array import array
import hashlib
import inspect
import sys
from collections import Counter
import json
from pathlib import Path
import time


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def chunk_ranges(length, prefix, batch, chunk_tokens):
    if not 0 <= prefix < length or batch <= 0 or chunk_tokens < batch:
        raise ValueError('invalid fixed-shape lengths or prefill budget')
    per_row = chunk_tokens // batch
    # Preserve the exact boundary where the resident prefix ends.
    start = 0
    for limit in ([prefix, length] if prefix else [length]):
        while start < limit:
            end = min(limit, start + per_row)
            yield start, end, end <= prefix
            start = end


def load_jobs(path):
    value=json.loads(path.read_text())
    jobs=value if isinstance(value,list) else [value]
    if not jobs:raise ValueError('empty fixed-shape job list')
    outputs=set()
    for job in jobs:
        if job['output'] in outputs:raise ValueError('duplicate fixed-shape output directory')
        outputs.add(job['output'])
        if not job['input_ids'] or not job['input_ids'][0]:raise ValueError('empty fixed-shape inputs')
        if job['warmups']<0 or job['repetitions']<=0 or job['output_tokens']<=0:
            raise ValueError('invalid fixed-shape repetition or output count')
        if (job['warmups']<5 or job['repetitions']<30) and not job.get('diagnostic_only'):
            raise ValueError('qualification needs five warmups and thirty repetitions')
    return jobs


def production_forward(runner):
    method=runner.forward
    original=getattr(method,'qvac_grid_unobserved_forward',None)
    return original.__get__(runner,type(runner)) if original is not None else method


def worker(server_args, port_args, bench_args, gpu_id, tp_rank):
    import torch
    from sglang.benchmark import one_batch as upstream
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    jobs = load_jobs(Path(bench_args.fixed_shape_job))
    if 'ranks' in inspect.signature(upstream.publish).parameters:
        upstream.publish(server_args, role='scheduler', ranks=upstream.SpawnRanks(
            world_rank=upstream.spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=0),
            gpu_id=gpu_id))
    else:
        upstream.publish(server_args, role='scheduler')
    if hasattr(upstream, '_init_process_global_configs'):
        upstream._init_process_global_configs()
    else:
        upstream.initialize_moe_config()
        upstream.initialize_fp8_gemm_config()
        upstream.initialize_fp4_gemm_config()
    cold = time.perf_counter()
    wrapper, _ = upstream.load_model(server_args, port_args, gpu_id, tp_rank)
    cold_seconds = time.perf_counter()-cold
    for index,job in enumerate(jobs):
        execute_job(wrapper,server_args,job,tp_rank,cold_seconds if index==0 else 0.0)


def execute_job(wrapper,server_args,job,tp_rank,cold_seconds):
    import torch
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams
    output=Path(job['output'])
    output.mkdir(parents=True,exist_ok=True)
    log=(output/f'rank-{tp_rank}.jsonl').open('x')
    runner=wrapper.torch_runner
    from upstream_observer.execution_settings import snapshot
    resolved_settings=snapshot(runner)
    pool_settings = dict(kv_capacity=int(runner.max_total_num_tokens),
                         recurrent_capacity=int(runner.req_to_token_pool.mamba_pool.size),
                         request_capacity=int(runner.req_to_token_pool.size))
    graph_settings = dict(
        decode_buckets=list(getattr(runner.decode_cuda_graph_runner, 'capture_bs', [])),
        prefill_buckets=list(getattr(runner.prefill_cuda_graph_runner, 'capture_num_tokens', [])))
    wrapper.synchronize()
    log.write(json.dumps(dict(kind='startup', seconds=cold_seconds,model_reused=cold_seconds==0.0,
                              server_args=vars(server_args),resolved_settings=resolved_settings), default=str) + '\n')
    log.flush()
    prompts = job['input_ids']
    batch_size = len(prompts)
    if pool_settings['request_capacity'] < batch_size:
        raise ValueError(f'resolved request capacity {pool_settings["request_capacity"]} '
                         f'is below batch {batch_size}; increase the recurrent/KV capacity')
    length = len(prompts[0])
    if any(len(p) != length for p in prompts):
        raise ValueError('this fixture requires uniform prompt lengths')
    prefix = job.get('resident_prefix_tokens', 0)
    ranges = list(chunk_ranges(length, prefix, batch_size, job['chunked_prefill_size']))
    from upstream_observer.gpu_timer import GpuTimer
    timer=GpuTimer(runner.gpu_id)
    restore_forward = runner.forward
    original_forward = production_forward(runner)
    original_replay = torch.cuda.CUDAGraph.replay
    replay_count = [0]
    def observe_replay(graph, *args, **kwargs):
        result = original_replay(graph, *args, **kwargs)
        replay_count[0] += 1
        return result
    torch.cuda.CUDAGraph.replay = observe_replay
    phase = {'iteration': -1, 'step': 0, 'seed': False, 'final_prefill': False}
    observed_padding = {}
    prefill_runner = runner.prefill_cuda_graph_runner
    if prefill_runner is not None and hasattr(prefill_runner, 'load_batch'):
        load_batch = prefill_runner.load_batch
        def observe_load_batch(*args, **kwargs):
            static = load_batch(*args, **kwargs)
            observed_padding['prefill'] = len(static.input_ids)
            return static
        prefill_runner.load_batch = observe_load_batch
    fixture = []
    first_shapes = []
    reference = (json.loads(Path(job['reference_fixture']).read_text())['steps']
                 if job.get('reference_fixture') else None)
    previous_kv = [[] for _ in prompts]

    def cpu(value):
        return value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value

    def observed_forward(fb, *args, **kwargs):
        # Metadata transfers happen before the timed interval on both engines.
        decode = fb.forward_mode.is_decode()
        lengths = cpu(fb.seq_lens)[:batch_size]
        req_rows = cpu(fb.req_pool_indices)[:batch_size]
        kv_rows = [cpu(runner.req_to_token_pool.req_to_token[r, :n])
                   for r, n in zip(req_rows, lengths)]
        states = cpu(runner.req_to_token_pool.get_mamba_indices(fb.req_pool_indices))[:batch_size]
        prefix_lengths = [n-1 for n in lengths] if decode else cpu(fb.extend_prefix_lens_cpu)
        extend_lengths = [1]*batch_size if decode else cpu(fb.extend_seq_lens_cpu)
        cache_loc = cpu(fb.out_cache_loc)
        offset = 0
        for i, (prefix_len, extend_len) in enumerate(zip(prefix_lengths, extend_lengths)):
            expected = previous_kv[i][:prefix_len] + cache_loc[offset:offset+extend_len]
            if kv_rows[i] != expected:
                raise RuntimeError('KV layout cannot be reconstructed from recorded allocation deltas')
            previous_kv[i] = expected
            offset += extend_len
        # Allocation deltas plus prefix lengths reconstruct the exact physical
        # layout. Avoid storing a quadratic copy of growing KV rows per step.
        shape = dict(decode=decode, input_ids=cpu(fb.input_ids),
                     sequence_lengths=lengths,
                     out_cache_loc=cpu(fb.out_cache_loc), state_slots=states,
                     prefix_lengths=prefix_lengths, extend_lengths=extend_lengths,
                     positions=cpu(fb.positions), real_batch=batch_size,
                     real_tokens=len(fb.input_ids), seed_prefix=phase['seed'])
        graph_runner = (runner.decode_cuda_graph_runner if decode
                        else runner.prefill_cuda_graph_runner)
        eligible = graph_runner is not None and graph_runner.can_run_graph(fb)
        shape['graph_eligible'] = bool(eligible)
        # The selected graph runner owns padding; verify its actual selection
        # after execution rather than asserting padding from the requested size.
        span=timer.span()
        span.begin()
        before_replays = replay_count[0]
        observer=sys.modules.get("sitecustomize")
        before_collectives=Counter(getattr(observer,"_COUNTS",{}))
        before_profiles=getattr(observer,"_AUTOTUNE_PROFILES",0)
        wall = time.perf_counter()
        result = original_forward(fb, *args, **kwargs)
        span.end()
        span.synchronize()
        wall_seconds = time.perf_counter() - wall
        backend=runner.attn_backend
        while hasattr(backend,'full_attn_backend'):backend=backend.full_attn_backend
        indices=getattr(getattr(backend,'forward_metadata',None),'kv_indices',None)
        if indices is not None:shape['kv_indices_dtype']=str(indices.dtype).removeprefix('torch.')
        shape['padded_batch'] = int(graph_runner.bs) if decode and eligible else batch_size
        shape['padded_tokens'] = (shape['padded_batch'] if decode else
            observed_padding['prefill']
            if eligible else shape['real_tokens'])
        logits = result.logits_output.next_token_logits[:batch_size].float()
        tokens = logits.argmax(-1)
        lps = logits.log_softmax(-1).gather(1, tokens[:, None]).flatten()
        record = dict(kind='forward', iteration=phase['iteration'], step=phase['step'],
                      seed_prefix=phase['seed'], forward_ms=span.milliseconds(),timing_backend="flashinfer_globaltimer",
                      wall_seconds=wall_seconds, shape_sha256=hashlib.sha256(canonical(shape)).hexdigest(),
                      output_ids=cpu(tokens), output_logprobs=cpu(lps),
                      can_run_graph=bool(result.can_run_graph),
                      cuda_graph_replays=replay_count[0]-before_replays,
                      autotune_profiles=(getattr(observer,"_AUTOTUNE_PROFILES",0)-before_profiles
                          if getattr(observer,"_AUTOTUNE_OBSERVER_INSTALLED",False) else None),
                      optimized_collectives=dict(Counter(getattr(observer,"_COUNTS",{}))-before_collectives))
        if eligible and record['cuda_graph_replays'] <= 0:
            raise RuntimeError('graph-eligible forward did not execute a CUDA graph replay')
        if phase['iteration'] == -1:
            fixture.append(dict(**shape, output_ids=record['output_ids'],
                                output_logprobs=record['output_logprobs']))
            first_shapes.append(record['shape_sha256'])
            if (phase['final_prefill'] and not decode) or job.get('record_all_logits'):
                # The last prefill's complete vocabulary permits distribution
                # comparisons without storing every decode's vocabulary.
                filename = output / f'logits-rank-{tp_rank}-step-{phase["step"]}.f32'
                with filename.open('xb') as f:
                    f.write(logits.contiguous().cpu().numpy().tobytes())
                fixture[-1]['logits_file'] = filename.name
        elif record['shape_sha256'] != first_shapes[phase['step']]:
            raise RuntimeError('execution shape changed between fixture and repetition')
        log.write(json.dumps(record, allow_nan=False) + '\n'); log.flush()
        phase['step'] += 1
        return result

    runner.forward = observed_forward
    torch.cuda.reset_peak_memory_stats(runner.gpu_id)
    with torch.inference_mode():
        for iteration in range(-1, job['warmups'] + job['repetitions']):
            iteration_started=time.time()
            phase.update(iteration=iteration, step=0)
            previous_kv[:] = [[] for _ in prompts]
            wrapper.clear()
            reqs = []
            for i, ids in enumerate(prompts):
                req = Req(rid=str(i), origin_input_text='', origin_input_ids=array('q', ids),
                          sampling_params=SamplingParams(temperature=0, ignore_eos=True,
                                                         max_new_tokens=job['output_tokens']))
                req.logprob_start_len = -1
                reqs.append(req)
            for start, stop, seed in ranges:
                phase['seed'] = seed
                phase['final_prefill'] = stop == length
                for req, ids in zip(reqs, prompts):
                    req.full_untruncated_fill_ids = array('q', ids[:stop])
                    if start:
                        req.prefix_indices = runner.req_to_token_pool.req_to_token[
                            req.kv.req_pool_idx, :start].to(req.prefix_indices.dtype)
                    req.set_extend_range(start, stop)
                next_ids, _, batch = wrapper.extend(reqs)
            phase['seed'] = False
            for _ in range(job['output_tokens'] - 1):
                # A latest-main baseline must see the same decode token IDs
                # even when its first greedy prediction differs. Preserve its
                # own predictions in the record, while teacher-forcing the
                # common computational fixture for the next forward.
                common = reference if reference is not None else fixture if iteration >= 0 else None
                if common is not None:
                    next_ids = torch.tensor(common[phase['step']]['input_ids'],
                                            device=next_ids.device, dtype=torch.int64)
                next_ids, _ = wrapper.decode(next_ids, batch)
            wrapper.synchronize()
            if iteration == -1:
                with (output / f'fixture-rank-{tp_rank}.json').open('x') as f:
                    json.dump(dict(schema=2, job=job, pool_settings=pool_settings,
                                   graph_settings=graph_settings, resolved_settings=resolved_settings, steps=fixture), f)
            log.write(json.dumps(dict(kind='iteration', iteration=iteration,started_unix=iteration_started,finished_unix=time.time(),
                measured=iteration >= job['warmups'], steps=phase['step'],
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())) + '\n')
            log.flush()
    if job.get('sampling_validation'):
        from controlled_sampling_upstream import validate
        validate(runner,batch,dict(job=job,steps=fixture),output,
                 draws=job['sampling_validation'].get('draws',2048),
                 seed=job['sampling_validation'].get('seed',1234),rank=tp_rank)
    runner.forward=restore_forward
    torch.cuda.CUDAGraph.replay=original_replay
    if prefill_runner is not None and hasattr(prefill_runner,'load_batch'):
        prefill_runner.load_batch=load_batch
    log.close()
    with (output/f"rank-{tp_rank}.done").open("x") as done:done.write("completed\n")


def run_production_workers(upstream,server_args,bench):
    # one_batch.main overwrites decode.max_bs with the largest benchmark
    # batch. Preserve the production server's resolved graph configuration;
    # reuse its initialization and rank launcher without that benchmark knob.
    server_args.resolve_once()
    upstream._set_envs_and_config(server_args)
    ports=upstream.PortArgs.init_new(server_args)
    if server_args.tp_size==1:
        worker(server_args,ports,bench,0,0)
        return
    local_count=server_args.tp_size//server_args.nnodes
    start=server_args.node_rank*local_count
    processes=[]
    try:
        for rank in range(start,start+local_count):
            with upstream.maybe_reindex_device_id(rank-start) as device:
                process=upstream.multiprocessing.Process(target=worker,args=(server_args,ports,bench,device,rank))
                process.start();processes.append(process)
        while any(process.is_alive() for process in processes):
            if any(process.exitcode not in (None,0) for process in processes):
                raise RuntimeError('a production-runner rank failed')
            for process in processes:process.join(timeout=.2)
        if any(process.exitcode!=0 for process in processes):raise RuntimeError('production-runner rank failed')
    finally:
        for process in processes:
            if process.is_alive():process.terminate()
        for process in processes:process.join()


def main():
    from sglang.benchmark import one_batch as upstream
    parser = argparse.ArgumentParser(description=__doc__)
    upstream.ServerArgs.add_cli_args(parser)
    upstream.BenchArgs.add_cli_args(parser)
    parser.add_argument('--fixed-shape-job', type=Path, required=True)
    args = parser.parse_args()
    bench = upstream.BenchArgs.from_cli_args(args)
    bench.fixed_shape_job = str(args.fixed_shape_job)
    jobs=load_jobs(args.fixed_shape_job)
    bench.batch_size=(max(len(job['input_ids']) for job in jobs),)
    bench.input_len=(max(len(job['input_ids'][0]) for job in jobs),)
    bench.output_len=(max(job['output_tokens'] for job in jobs),)
    run_production_workers(upstream,upstream.ServerArgs.from_cli_args(args),bench)
    # one_batch's main historically does not propagate child exit status.
    for job in jobs:
        for rank in range(args.tp_size):
            path = Path(job['output']) / f'rank-{rank}.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if not rows or rows[-1].get('iteration') != job['warmups'] + job['repetitions'] - 1:
                raise RuntimeError(f'rank {rank} did not complete all repetitions')
            if job.get('sampling_validation') and not (Path(job['output'])/f'sampling-upstream-rank-{rank}.json').is_file():
                raise RuntimeError(f'rank {rank} did not complete controlled sampling')


if __name__ == '__main__':
    main()
