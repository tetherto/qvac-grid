"""Opt-in execution observation for unmodified SGLang server processes.

Add this directory to PYTHONPATH and set QVAC_GRID_UPSTREAM_TRACE_DIR. Import
hooks preserve all original calls and returns. They record actual forwards,
CUDA graph replay calls and captured optimized collective calls. GPU events
are drained by a separate thread without synchronizing the serving thread.
"""
import atexit
from collections import Counter, deque
import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import weakref

_ROOT=os.environ.get('QVAC_GRID_UPSTREAM_TRACE_DIR')
_CAPTURE=threading.local()
_SCHEDULER=threading.local()
_GRAPH_COLLECTIVES=weakref.WeakKeyDictionary()
_COUNTS=Counter()
_REPLAYS=0
_AUTOTUNE_PROFILES=0
_AUTOTUNE_OBSERVER_INSTALLED=False


def install_autotune_observer(module):
    global _AUTOTUNE_OBSERVER_INSTALLED
    def observe(original):
        @functools.wraps(original)
        def profile(*args,**kwargs):
            global _AUTOTUNE_PROFILES
            _AUTOTUNE_PROFILES+=1
            return original(*args,**kwargs)
        return profile
    names=[name for name in dir(module.AutoTuner) if name.startswith('_profile_single_kernel')]
    if not names:raise RuntimeError('FlashInfer profiler observation is unsupported by this release')
    for name in names:setattr(module.AutoTuner,name,observe(getattr(module.AutoTuner,name)))
    _AUTOTUNE_OBSERVER_INSTALLED=True


def scheduler_observations(batch):
    rows={}
    for req in batch.reqs:
        stats=req.time_stats
        if stats.scheduler_recv_time>0 and stats.forward_entry_time>=stats.scheduler_recv_time:
            rows[req.rid]=dict(queue_seconds=stats.forward_entry_time-stats.scheduler_recv_time,
                upstream_queue_seconds=stats.get_queueing_time(),cached_tokens=req.cached_tokens)
    return rows


def install_scheduler_observer(module):
    original=module.Scheduler.run_batch
    @functools.wraps(original)
    def run_batch(scheduler,batch,*args,**kwargs):
        previous=getattr(_SCHEDULER,'rows',{})
        _SCHEDULER.rows=scheduler_observations(batch)
        try:return original(scheduler,batch,*args,**kwargs)
        finally:_SCHEDULER.rows=previous
    module.Scheduler.run_batch=run_batch


def count_collective(original, name, optional=False):
    @functools.wraps(original)
    def observed(*args, **kwargs):
        result=original(*args, **kwargs)
        if not optional or result is not None:
            graph=getattr(_CAPTURE,'graph',None)
            if graph is None:
                _COUNTS[name]+=1
            else:
                _GRAPH_COLLECTIVES.setdefault(graph,Counter())[name]+=1
        return result
    return observed


def install_graph_observer(torch):
    graph_type=torch.cuda.CUDAGraph
    begin,end,replay=graph_type.capture_begin,graph_type.capture_end,graph_type.replay
    @functools.wraps(begin)
    def capture_begin(graph,*args,**kwargs):
        result=begin(graph,*args,**kwargs)
        _CAPTURE.graph=graph
        _GRAPH_COLLECTIVES[graph]=Counter()
        return result
    @functools.wraps(end)
    def capture_end(graph,*args,**kwargs):
        try:return end(graph,*args,**kwargs)
        finally:_CAPTURE.graph=None
    @functools.wraps(replay)
    def graph_replay(graph,*args,**kwargs):
        global _REPLAYS
        result=replay(graph,*args,**kwargs)
        _REPLAYS+=1
        _COUNTS.update(_GRAPH_COLLECTIVES.get(graph,{}))
        return result
    graph_type.capture_begin=capture_begin
    graph_type.capture_end=capture_end
    graph_type.replay=graph_replay


def install_model_observer(module):
    import torch
    install_graph_observer(torch)
    original=module.ModelRunner.forward
    state={}

    def initialize(runner):
        if state:return
        Path(_ROOT).mkdir(parents=True,exist_ok=True)
        device=runner.gpu_id
        from gpu_timer import GpuTimer
        timer=GpuTimer(device)
        from execution_settings import snapshot
        with (Path(_ROOT)/f'settings-gpu{device}.json').open('x') as settings:
            json.dump(snapshot(runner),settings,indent=2)
        pending=deque();stop=threading.Event()
        output=(Path(_ROOT)/f'forward-pid{os.getpid()}-gpu{device}.jsonl').open('x')
        def drain():
            try:
                with torch.cuda.device(device):
                    while not stop.is_set() or pending:
                        if pending:
                            span,record=pending[0]
                            if span.query():
                                pending.popleft()
                                record['forward_ms']=span.milliseconds()
                                record['timing_backend']='flashinfer_globaltimer'
                                output.write(json.dumps(record,allow_nan=False)+'\n');output.flush()
                                continue
                        stop.wait(.01) if not stop.is_set() else time.sleep(.01)
            except BaseException:
                (Path(_ROOT)/f'error-pid{os.getpid()}.txt').write_text(traceback.format_exc())
            finally:output.close()
        thread=threading.Thread(target=drain,name='qvac-forward-observer',daemon=True)
        state.update(pending=pending,stop=stop,thread=thread,sequence=0,prefill_tokens=None,timer=timer)
        prefill=runner.prefill_cuda_graph_runner
        if prefill is not None and hasattr(prefill,'load_batch'):
            load=prefill.load_batch
            @functools.wraps(load)
            def load_batch(*args,**kwargs):
                static=load(*args,**kwargs)
                state['prefill_tokens']=int(static.input_ids.numel())
                return static
            prefill.load_batch=load_batch
        thread.start()
        def shutdown():
            stop.set();thread.join(timeout=30)
            if pending:
                (Path(_ROOT)/f'incomplete-pid{os.getpid()}.json').write_text(json.dumps(dict(pending=len(pending))))
        atexit.register(shutdown)

    @functools.wraps(original)
    def forward(runner,batch,*args,**kwargs):
        initialize(runner)
        # CPU metadata already owned by ForwardBatch. Do not copy CUDA tensors
        # to the host or wait for any GPU work in the serving thread.
        def cpu_list(value):
            if value is None:return None
            if isinstance(value,torch.Tensor):
                return None if value.is_cuda else value.tolist()
            return list(value)
        decode=batch.forward_mode.is_decode()
        record=dict(sequence=state['sequence'],started_unix=time.time(),
            mode='decode' if decode else 'prefill',real_batch=int(batch.batch_size),
            real_tokens=int(batch.input_ids.numel()),request_ids=getattr(batch,'rids',None),
            sequence_lengths=cpu_list(getattr(batch,'seq_lens_cpu',None)),
            extend_lengths=cpu_list(getattr(batch,'extend_seq_lens_cpu',None)),
            prefix_lengths=cpu_list(getattr(batch,'extend_prefix_lens_cpu',None)))
        scheduling=getattr(_SCHEDULER,'rows',{})
        rids=record['request_ids'] or []
        if rids and all(rid in scheduling for rid in rids):
            for key in ('queue_seconds','upstream_queue_seconds','cached_tokens'):
                record[key]=[scheduling[rid][key] for rid in rids]
            record['queue_scope']='scheduler receive to first admitted forward'
        state['sequence']+=1
        torch.cuda.reset_peak_memory_stats(runner.gpu_id)
        span=state["timer"].span()
        before=Counter(_COUNTS);before_replays=_REPLAYS;before_profiles=_AUTOTUNE_PROFILES
        state['prefill_tokens']=None
        span.begin()
        result=original(runner,batch,*args,**kwargs)
        span.end()
        graph=(runner.decode_cuda_graph_runner if decode else runner.prefill_cuda_graph_runner)
        record.update(memory_scope='forward_allocator_peak',cuda_graph_replays=_REPLAYS-before_replays,
            autotune_profiles=_AUTOTUNE_PROFILES-before_profiles if _AUTOTUNE_OBSERVER_INSTALLED else None,
            optimized_collectives=dict(_COUNTS-before),can_run_graph=bool(result.can_run_graph),
            padded_batch=int(graph.bs) if decode and result.can_run_graph else record['real_batch'],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(runner.gpu_id))
        record['padded_tokens']=record['padded_batch'] if decode else (state['prefill_tokens'] or record['real_tokens'])
        state['pending'].append((span,record))
        return result
    # The fixed-shape driver owns its timer and allocator observation. Expose
    # only our wrapped function so it can avoid double instrumentation without
    # removing the server's own decorators or the graph/collective observers.
    forward.qvac_grid_unobserved_forward=original
    module.ModelRunner.forward=forward


_CALLBACKS={
    'flashinfer.autotuner':install_autotune_observer,
    'sglang.srt.managers.scheduler':install_scheduler_observer,
    'sglang.srt.model_executor.model_runner':install_model_observer,
    'flashinfer.comm':lambda m:setattr(m,'allreduce_fusion',
        count_collective(m.allreduce_fusion,'flashinfer_allreduce_fusion')),
    'sglang.srt.distributed.device_communicators.custom_all_reduce':lambda m:setattr(m.CustomAllreduce,'custom_all_reduce',
        count_collective(m.CustomAllreduce.custom_all_reduce,'custom_all_reduce',optional=True)),
    'sglang.srt.distributed.device_communicators.custom_all_reduce_v2':lambda m:setattr(m.CustomAllReduceV2,'custom_all_reduce',
        count_collective(m.CustomAllReduceV2.custom_all_reduce,'custom_all_reduce_v2',optional=True)),
}

class ObserverLoader(importlib.abc.Loader):
    def __init__(self,loader,callback):self.loader,self.callback=loader,callback
    def create_module(self,spec):return self.loader.create_module(spec)
    def exec_module(self,module):
        self.loader.exec_module(module)
        self.callback(module)
    def __getattr__(self,name):return getattr(self.loader,name)

class ObserverFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname not in _CALLBACKS:return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path,target)
        if spec is not None:
            spec.loader=ObserverLoader(spec.loader,_CALLBACKS[fullname])
        return spec

if _ROOT:sys.meta_path.insert(0,ObserverFinder())
