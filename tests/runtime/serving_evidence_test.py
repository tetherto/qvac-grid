import importlib.util
from pathlib import Path
import unittest
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).parents[2] / "tools/benchmark"))
from freeze_http_trace import make_trace, materialize
from collect_upstream_metrics import split_message
from compare_controlled_sampling import compare as compare_sampling
from summarize_execution import summarize as summarize_execution

root = Path(__file__).parents[2]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, root / path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module
prefix = load('prefix', 'tools/upstream_reference/prefix_cache_serving.py')
http = load('http', 'tools/benchmark/replay_http_trace.py')

class ServingEvidenceTest(unittest.TestCase):
    def test_autotune_observer_preserves_candidates_and_return_values(self):
        observer=load('autotune_observer','tools/benchmark/upstream_observer/sitecustomize.py')
        calls=[]
        class AutoTuner:
            def _profile_single_kernel(self,runner,inputs,tactic,**kwargs):
                calls.append((runner,inputs,tactic,kwargs));return tactic+.25
        observer.install_autotune_observer(SimpleNamespace(AutoTuner=AutoTuner))
        tuner=AutoTuner();inputs=object()
        for tactic in range(7):
            self.assertEqual(tuner._profile_single_kernel('runner',inputs,tactic,mode='all'),tactic+.25)
        self.assertEqual([c[2] for c in calls],list(range(7)))
        self.assertTrue(all(c[1] is inputs for c in calls))
        self.assertEqual(observer._AUTOTUNE_PROFILES,7)
        self.assertTrue(observer._AUTOTUNE_OBSERVER_INSTALLED)

    def test_scheduler_observer_reads_times_without_changing_the_batch(self):
        observer=load('scheduler_observer','tools/benchmark/upstream_observer/sitecustomize.py')
        stats=SimpleNamespace(scheduler_recv_time=10.,forward_entry_time=10.5,get_queueing_time=lambda:.4)
        req=SimpleNamespace(rid='r',time_stats=stats,cached_tokens=128)
        batch=SimpleNamespace(reqs=[req]);seen=[]
        class Scheduler:
            def run_batch(self,actual):
                self.asserted=actual is batch
                seen.append(dict(observer._SCHEDULER.rows));return 42
        observer.install_scheduler_observer(SimpleNamespace(Scheduler=Scheduler))
        scheduler=Scheduler();self.assertEqual(scheduler.run_batch(batch),42)
        self.assertTrue(scheduler.asserted)
        self.assertEqual(seen,[dict(r=dict(queue_seconds=.5,upstream_queue_seconds=.4,cached_tokens=128))])
        self.assertEqual(observer._SCHEDULER.rows,{})
        self.assertEqual(stats.forward_entry_time,10.5)

    def test_forward_evidence_joins_requests_and_rejects_gaps(self):
        trace=dict(events=[dict(id='e',payload=dict(rid=['a','b'],input_ids=[[1,2,3,4,5],[1,2,6,7,8]]))])
        response=dict(failures=[],completed_requests=2,wall_seconds=.5,completed_output_tokens=4,requests=[dict(event_id='e',index=i,
            ttft_seconds=.1,e2e_seconds=.2,itl_seconds=[.1],coalesced_tokens=0,meta_info={}) for i in range(2)])
        rows=[dict(sequence=0,mode='prefill',request_ids=['a','b'],real_batch=2,padded_batch=2,
                   padded_tokens=8,real_tokens=6,forward_ms=2,piecewise_replays=65,queue_seconds=[.01,.02],
                   cached_tokens=[2,2],peak_allocated_bytes_per_rank=[100,110]),
              dict(sequence=1,mode='decode',request_ids=['a','b'],real_batch=2,padded_batch=2,
                   forward_ms=1,graph_replay=True,collective_graph_nodes_replayed=128,
                   peak_allocated_bytes_per_rank=[120,130])]
        for row in rows:row.update(memory_scope='forward_allocator_peak',timing_backend='flashinfer_globaltimer')
        result=summarize_execution(trace,response,[rows],'native')
        self.assertEqual(result['optimization_evidence']['cache_hit_tokens'],4)
        self.assertEqual(result['cache_hit_rates'],dict(tokens=.4,requests=1.,requested_prompt_tokens=10))
        self.assertEqual(result['optimization_evidence']['optimized_collectives'],128)
        self.assertEqual(result['metrics']['prefill_forward_tokens_per_second'],3000)
        self.assertEqual(result['metrics']['peak_gpu_bytes_per_rank'],[120,130])
        self.assertEqual(result['errors'],['fewer than 1000 completed requests'])
        upstream=[dict(row,peak_allocated_bytes=100,autotune_profiles=0) for row in rows]
        self.assertEqual(summarize_execution(trace,response,[upstream],'upstream')['errors'],
                         ['fewer than 1000 completed requests'])
        upstream[1]['autotune_profiles']=1
        self.assertIn('autotuning occurred during measured forwards',
                      summarize_execution(trace,response,[upstream],'upstream')['errors'])
        rows[0]['forward_ms']=-.01
        self.assertIn('non-positive or non-finite forward timing',summarize_execution(trace,response,[rows],'native')['errors'])
        rows[0]['forward_ms']=2
        rows[1]['sequence']=3
        self.assertIn('forward sequence gap',summarize_execution(trace,response,[rows],'native')['errors'])
        for row in rows:row['request_ids']=['unrelated-a','unrelated-b']
        missing=summarize_execution(trace,response,[rows],'native')
        self.assertIn('no identified timed forwards',missing['errors'])
        self.assertEqual(missing['optimization_evidence'],{})
        self.assertEqual(missing['metrics'],{})

    def test_controlled_sampling_requires_complete_finite_observations(self):
        fixture=dict(batch=2,draws=100,cases=[dict(name='x')])
        good=dict(cases=[dict(name='x',draws_per_row=100,sampled_logprobs_finite=True,
            histogram={'1':100,'2':100},histograms_per_row=[{'1':100},{'2':100}])])
        self.assertEqual(compare_sampling(fixture,good,good)['status'],'pass')
        swapped=dict(cases=[dict(good['cases'][0],histograms_per_row=[{'2':100},{'1':100}])])
        self.assertEqual(compare_sampling(fixture,good,swapped)['status'],'fail')
        bad=dict(cases=[dict(name='x',draws_per_row=100,sampled_logprobs_finite=True,histogram={'1':200})])
        self.assertEqual(compare_sampling(fixture,good,bad)['status'],'fail')
        bad['cases'][0]['histogram']={'1':1}
        self.assertIn('incomplete',compare_sampling(fixture,good,bad)['errors'][0])
        bad['cases'][0]['histogram']={'1':100,'2':100}
        bad['cases'][0]['sampled_logprobs_finite']=False
        self.assertEqual(compare_sampling(fixture,good,bad)['status'],'fail')

    def test_collective_observation_counts_actual_graph_replay(self):
        observer=load('observer','tools/benchmark/upstream_observer/sitecustomize.py')
        class Graph:
            def capture_begin(self):pass
            def capture_end(self):pass
            def replay(self):pass
        observer.install_graph_observer(SimpleNamespace(cuda=SimpleNamespace(CUDAGraph=Graph)))
        run=observer.count_collective(lambda:42,'optimized')
        skipped=observer.count_collective(lambda:None,'optional',optional=True)
        graph=Graph();graph.capture_begin();run();run();skipped();graph.capture_end()
        self.assertEqual(dict(observer._COUNTS),{})
        graph.replay();graph.replay()
        self.assertEqual(dict(observer._COUNTS),{'optimized':4})
        self.assertEqual(observer._REPLAYS,2)
        run()
        self.assertEqual(observer._COUNTS['optimized'],5)

    def test_v2_collective_and_flashinfer_fusion_are_observed(self):
        observer=load('collective_versions','tools/benchmark/upstream_observer/sitecustomize.py')
        class V2:
            def custom_all_reduce(self,value):return value
        observer._CALLBACKS['sglang.srt.distributed.device_communicators.custom_all_reduce_v2'](
            SimpleNamespace(CustomAllReduceV2=V2))
        tensor=object();self.assertIs(V2().custom_all_reduce(tensor),tensor)
        comm=SimpleNamespace(allreduce_fusion=lambda **kwargs:None)
        observer._CALLBACKS['flashinfer.comm'](comm)
        self.assertIsNone(comm.allreduce_fusion(input=tensor))
        self.assertEqual(dict(observer._COUNTS),dict(custom_all_reduce_v2=1,flashinfer_allreduce_fusion=1))

    def test_upstream_telemetry_multipart_protocol(self):
        self.assertEqual(split_message([b'',(123).to_bytes(8,'big'),b'payload']),(123,b'payload'))
        for frames in ([b'payload'],[b'',b'123',b'payload'],[b'wrong',(1).to_bytes(8,'big'),b'payload']):
            with self.assertRaises(ValueError):split_message(frames)

    def test_arrival_trace_is_frozen_and_completes_full_batches(self):
        args=('c'*64,'http-batch',64,128,32,'miss',1.25,'a'*64)
        trace=make_trace(*args)
        self.assertEqual(trace,make_trace(*args))
        self.assertEqual(sum(len(e['corpus_rows']) for e in trace['events']),1024)
        self.assertEqual(len({i for e in trace['events'] for i in e['corpus_rows']}),1024)
        self.assertTrue(all(a['arrival_s']<b['arrival_s'] for a,b in zip(trace['events'],trace['events'][1:])))

    def test_compact_payload_expansion_preserves_cache_workload(self):
        rows=[dict(input_ids=[i]*128) for i in range(1000)]
        repeated=make_trace('c'*64,'http-trace',4,128,32,'repeated',1,'a'*64)
        events=materialize(repeated,rows)
        self.assertEqual(events[0]['payload']['input_ids'],events[4]['payload']['input_ids'])
        self.assertNotEqual(events[0]['payload']['rid'],events[4]['payload']['rid'])
        shared=make_trace('c'*64,'http-trace',4,128,32,'shared-prefix',1,'a'*64)
        events=materialize(shared,rows)
        self.assertEqual(events[0]['payload']['input_ids'][:96],events[4]['payload']['input_ids'][:96])
        self.assertNotEqual(events[0]['payload']['input_ids'][96:],events[4]['payload']['input_ids'][96:])

    def test_null_or_nan_logprob_fails(self):
        def result(lp):
            return dict(status='completed', cases=[dict(name='cold', input_ids=[1],
                output_ids=[2], cached_tokens=0, logprobs=[[lp, 2, None]])])
        for lp in (None, float('nan'), -0.2):
            self.assertEqual(prefix.compare(result(-0.1), result(lp))['status'], 'fail')
        self.assertEqual(prefix.compare(result(-0.1), result(-0.1))['status'], 'pass')

    def test_failed_partial_stream_not_counted(self):
        chunk = dict(seconds=0.1, data=dict(output_ids=[2], meta_info={}))
        result = http.summarize([dict(status='failed', event_id='x', chunks=[chunk], e2e_seconds=1)])
        self.assertEqual(result['completed_requests'], 0)
        self.assertFalse(result['request_p99_eligible'])

    def test_batched_stream_indices_and_logprob_ids(self):
        records = [dict(status='completed', event_id='a', e2e_seconds=.3, chunks=[
            dict(seconds=.1, data=[dict(output_ids=[2]), dict(output_ids=[3])]),
            dict(seconds=.2, data=dict(index=1, meta_info={'output_token_logprobs': [[-.1, 3, None], [-.2, 4, None]]}))])]
        result = http.summarize(records)
        self.assertEqual(result['completed_requests'], 2)
        self.assertEqual(result['requests'][1]['output_ids'], [3, 4])
        self.assertEqual(result['requests'][1]['itl_seconds'], [.1])
        self.assertFalse(result['request_p99_eligible'])

    def test_successful_http_with_truncated_batch_is_failure(self):
        record = dict(status='completed', event_id='a', e2e_seconds=.3,
                      expected_requests=2, expected_output_tokens=2,
                      chunks=[dict(seconds=.1, data=dict(output_ids=[2]))])
        result = http.summarize([record])
        self.assertEqual(result['completed_requests'], 0)
        self.assertEqual(len(result['failures']), 1)

    def test_batched_request_completion_is_individual(self):
        record=dict(status='completed',event_id='a',e2e_seconds=3,chunks=[
            dict(seconds=1,data=dict(index=0,output_ids=[2],meta_info=dict(finish_reason={'type':'length'}))),
            dict(seconds=2,data=dict(index=1,output_ids=[3],meta_info=dict(finish_reason={'type':'length'})))])
        result=http.summarize([record])
        self.assertEqual([r['e2e_seconds'] for r in result['requests']],[1,2])
        self.assertEqual([r['http_batch_e2e_seconds'] for r in result['requests']],[3,3])

    def test_coalesced_tokens_are_explicit(self):
        record = dict(status='completed', event_id='a', e2e_seconds=.3,
                      chunks=[dict(seconds=.1, data=dict(output_ids=[2, 3])),
                              dict(seconds=.3, data=dict(output_ids=[2, 3, 4]))])
        row = http.summarize([record])['requests'][0]
        self.assertEqual(row['coalesced_tokens'], 1)
        self.assertAlmostEqual(row['mean_itl_seconds'], .1)

unittest.main()
