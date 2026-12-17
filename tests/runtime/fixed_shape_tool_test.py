import importlib.util
from pathlib import Path
import unittest
import tempfile
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parents[2]/"tools/benchmark"))
from compare_fixed_shape import compare
from controlled_sampling_upstream import sampling_inputs
from fixed_evidence import native_allocation_errors

p = Path(__file__).parents[2] / 'tools/benchmark/fixed_shape_upstream.py'
spec = importlib.util.spec_from_file_location('fixed_shape_upstream', p)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class FixedShapeTest(unittest.TestCase):
    def test_stale_fixed_binary_cannot_supply_production_allocation_evidence(self):
        old=[dict(kind='startup'),dict(kind='iteration',peak_allocated_bytes_per_rank=[100])]
        self.assertTrue(native_allocation_errors(old))
        current=[dict(kind='startup',decode_graph_shared_pool=True,
                      decode_graph_shared_leader_inputs=True,weight_load_allocator_released=True,
                      collective_workspace_tokens=8192),
                 dict(kind='iteration',peak_allocated_bytes_per_rank=[100],peak_reserved_bytes_per_rank=[120])]
        self.assertEqual(native_allocation_errors(current),[])
        current[0]['decode_graph_shared_pool']=False
        self.assertTrue(native_allocation_errors(current))

    def test_sampler_uses_common_logits_when_model_revisions_differ(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);reference=root/'pinned';candidate=root/'latest'
            reference.mkdir();candidate.mkdir()
            step=dict(decode=False,logits_file='prefill.f32',output_ids=[11])
            expected=dict(job=dict(input_ids=[[1,2]]),steps=[step])
            (reference/'fixture.json').write_text(json.dumps(expected))
            (reference/'prefill.f32').write_bytes(b'pinned logits')
            (candidate/'prefill.f32').write_bytes(b'different model logits')
            actual=dict(job=dict(reference_fixture=str(reference/'fixture.json')),
                        steps=[dict(step,output_ids=[22])])
            fixture,source,raw,path=sampling_inputs(actual,candidate)
            self.assertEqual(raw,b'pinned logits')
            self.assertEqual(source['output_ids'],[11])
            self.assertEqual(fixture['job']['input_ids'],[[1,2]])
            self.assertEqual(path,reference/'prefill.f32')

    def test_fixed_driver_removes_only_its_duplicate_observer(self):
        calls=[]
        class Runner:
            def forward(self,value):
                calls.append('upstream');return value+1
        original=Runner.forward
        def observed(self,value):
            calls.append('observer');return original(self,value)
        observed.qvac_grid_unobserved_forward=original
        Runner.forward=observed
        runner=Runner()
        self.assertEqual(module.production_forward(runner)(2),3)
        self.assertEqual(calls,['upstream'])
        runner.forward(3)
        self.assertEqual(calls,['upstream','observer','upstream'])
        Runner.forward=original
        self.assertEqual(module.production_forward(runner)(4),5)

    def test_fixed_runner_preserves_production_graph_configuration(self):
        calls=[]
        args=SimpleNamespace(tp_size=1,cuda_graph_config={'decode':{'max_bs':64}},
                             resolve_once=lambda:calls.append('resolve'))
        upstream=SimpleNamespace(_set_envs_and_config=lambda a:calls.append('environment'),
                                 PortArgs=SimpleNamespace(init_new=lambda a:'ports'))
        with patch.object(module,'worker') as run:
            module.run_production_workers(upstream,args,'bench')
            run.assert_called_once_with(args,'ports','bench',0,0)
        self.assertEqual(calls,['resolve','environment'])
        self.assertEqual(args.cuda_graph_config,{'decode':{'max_bs':64}})

    def test_job_bundle_keeps_complete_warmup_contract(self):
        job=dict(input_ids=[[1,2]],output_tokens=2,warmups=5,repetitions=30,output='one')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'jobs.json'
            path.write_text(json.dumps([job,dict(job,output='two')]))
            self.assertEqual(len(module.load_jobs(path)),2)
            for jobs in ([],[job,job],[dict(job,warmups=4)],[dict(job,repetitions=0,diagnostic_only=True)]):
                path.write_text(json.dumps(jobs))
                with self.assertRaises(ValueError):module.load_jobs(path)

    def test_chunks_preserve_resident_boundary_and_budget(self):
        for length in (128, 1024, 8192, 32768):
            for batch in (1, 2, 4, 8, 16, 32, 64):
                for prefix in (0, length*3//4, length-64):
                    rows=list(module.chunk_ranges(length,prefix,batch,8192))
                    self.assertEqual(rows[0][0],0)
                    self.assertEqual(rows[-1][1],length)
                    self.assertEqual(sum(b-a for a,b,seed in rows if seed),prefix)
                    for i,(a,b,seed) in enumerate(rows):
                        self.assertLessEqual((b-a)*batch,8192)
                        self.assertGreater(b,a)
                        if i: self.assertEqual(rows[i-1][1],a)
                        self.assertEqual(seed,b<=prefix)
    def test_shape_or_correctness_mismatch_is_unqualified(self):
        shape=dict(input_ids=[10],positions=[0],out_cache_loc=[1],state_slots=[1],
                   sequence_lengths=[1],prefix_lengths=[0],extend_lengths=[1],
                   real_batch=1,padded_batch=1,padded_tokens=1)
        fixture=dict(job=dict(warmups=0,repetitions=1),steps=[shape])
        record=dict(**shape,step=0,greedy_match=True,max_logprob_difference=0,
                    full_vocabulary_max_logit_difference=0,forward_ms=1)
        records=[dict(**record,iteration=i) for i in (-1,0)]
        self.assertEqual(compare(fixture,records)['status'],'pass')
        records[0]['state_slots']=[2]
        self.assertEqual(compare(fixture,records)['status'],'fail')
        records[0]['state_slots']=[1]
        fixture['steps'][0]['kv_indices_dtype']='int64'
        for row in records:row['kv_indices_dtype']='int32'
        self.assertTrue(compare(fixture,records)['shape_errors'])
        for row in records:row['kv_indices_dtype']='int64'
        self.assertEqual(compare(fixture,records)['shape_errors'],[])
        records[1]['greedy_match']=False
        self.assertEqual(compare(fixture,records)['status'],'fail')

    def test_invalid_shape_rejected(self):
        for values in ((0,0,1,8192),(128,128,1,8192),(128,-1,1,8192),(128,0,64,32)):
            with self.assertRaises(ValueError): list(module.chunk_ranges(*values))

if __name__=='__main__': unittest.main()
