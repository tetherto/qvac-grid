"""Reject incomplete execution observations and mutable provenance."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).parents[2]/'tools/benchmark'))
from evidence_contract import autotune_evidence,sha256,matched_settings,completed_forwards,validate_warmup
from fixed_evidence import summarize
from build_campaign_profiles import build
from record_autotune_validation import verdict
from trace_window import complete_offset,read_window
from memory_evidence import summarize as memory_summary
sys.path.insert(0,str(Path(__file__).parents[2]/'tools/upstream_reference'))
from tune_observed_gemms import operations,retained_choices
from campaign_host import verify_inputs
from compilation_evidence import audit as audit_compilation
from autotune_coverage import audit as audit_coverage
import warmup_graph_shapes
from unittest.mock import patch


class EvidenceContractTest(unittest.TestCase):
    def test_cache_extension_preserves_existing_tactic_choices(self):
        old={'_version':'old','a':['cutlass',4],'b':['cublas',2]}
        new=dict(old,c=['cute-dsl',[1,2]])
        new['_version']='new'
        self.assertEqual(retained_choices(old,new)['status'],'pass')
        new['a']=['cutlass',7];del new['b']
        result=retained_choices(old,new)
        self.assertEqual(result['status'],'fail')
        self.assertEqual(result['changed'],['a']);self.assertEqual(result['missing'],['b'])

    def test_graph_replay_warmup_retains_failures_and_never_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'warmup';calls=[]
            def server(url,path,payload,timeout):
                calls.append(path)
                if path=='/flush_cache':return 'ok'
                return [dict(output_ids=[1]) for _ in payload['input_ids']]
            with patch.object(warmup_graph_shapes,'post',side_effect=server):
                with self.assertRaisesRegex(ValueError,'token count'):
                    warmup_graph_shapes.warmup('url',[dict(input_ids=[1,2])]*3,3,2,output,30)
                before=len(calls)
                with self.assertRaisesRegex(RuntimeError,'not retried'):
                    warmup_graph_shapes.warmup('url',[dict(input_ids=[1,2])]*3,3,2,output,30)
                self.assertEqual(len(calls),before)
            self.assertEqual(json.loads((output/'result.json').read_text())['status'],'fail')
            self.assertTrue((output/'requests.jsonl').read_text())

    def test_graph_replay_warmup_is_once_per_server_and_covers_admitted_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'warmup';sizes=[]
            def server(url,path,payload,timeout):
                if path=='/flush_cache':return 'ok'
                sizes.append(len(payload['input_ids']))
                return [dict(output_ids=[1,2]) for _ in payload['input_ids']]
            with patch.object(warmup_graph_shapes,'post',side_effect=server):
                first=warmup_graph_shapes.warmup('url',[dict(input_ids=[1,2])]*3,3,2,output,30)
                second=warmup_graph_shapes.warmup('url',[dict(input_ids=[1,2])]*3,3,2,output,30)
            self.assertEqual(sizes,[1,2,3]);self.assertEqual(first,second)

    def test_captured_untuned_tactic_invalidates_optimized_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'server.log'
            path.write_text('autotuning completed\n')
            self.assertEqual(audit_coverage(path)['status'],'pass')
            warning='No tuned config covers fp4_gemm input_shapes=((64, 2560), (2560, 248320)); falling back to runner=CutlassFp4GemmRunner tactic=-1.'
            path.write_text('capturing graph\r'+warning+'\ngraph replay: profiling_calls=0\n')
            result=audit_coverage(path)
            self.assertEqual(result['status'],'fail')
            self.assertEqual(len(result['uncovered_configurations']),1)
            self.assertEqual(result['sha256'],sha256(path))

    def test_compilation_after_warmup_invalidates_timing_without_deleting_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);kernel=root/'attention.cubin';kernel.write_bytes(b'compiled')
            os.utime(kernel, (1,1))
            self.assertEqual(audit_compilation({'triton':directory},[[2,3]])['status'],'pass')
            os.utime(kernel, (2.5,2.5))
            result=audit_compilation({'triton':directory},[[2,3]])
            self.assertEqual(result['status'],'fail')
            self.assertEqual(result['writes_during_measurement'][0]['sha256'],sha256(kernel))
            self.assertTrue(kernel.exists())
            with self.assertRaises(ValueError):audit_compilation({},[[2,3]])
            with self.assertRaises(ValueError):audit_compilation({'missing':str(root/'missing')},[[2,3]])

    def test_host_preparation_rejects_changed_binary_or_package(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'binary';path.write_bytes(b'validated')
            config=dict(files=[dict(path=str(path),sha256=sha256(path))])
            verify_inputs(config)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'frozen input changed'):verify_inputs(config)

    def test_observed_gemm_preparation_covers_prefill_and_missing_head(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'cache.json';log=root/'server.log'
            cache.write_text(json.dumps({repr(('fp4_gemm','CutlassFp4GemmRunner',((64,16),(16,128)),())):['CutlassFp4GemmRunner',2]}))
            log.write_text('No tuned config covers fp4_gemm input_shapes=((8192, 16), (16, 128)); falling back to runner=CutlassFp4GemmRunner tactic=-1\n'
                'No tuned config covers fp4_gemm input_shapes=((32, 16), (16, 1024)); falling back to runner=CutlassFp4GemmRunner tactic=-1\n')
            self.assertEqual([(r['m'],r['n'],r['k']) for r in operations(cache,[log])],[(8192,128,32),(32,1024,32)])
            log.write_text(log.read_text().replace('CutlassFp4GemmRunner','CuteDSLFp4GemmRunner'))
            rows=operations(cache,[log])
            self.assertEqual({r['backend'] for r in rows},{'cutlass','cute-dsl'})
            self.assertEqual(max(r['m'] for r in rows if r['backend']=='cute-dsl'),8192)
            log.write_text(log.read_text().replace('CuteDSLFp4GemmRunner','CutlassFp4GemmRunner'))
            log.write_text(log.read_text().replace('CutlassFp4GemmRunner','UnknownRunner'))
            with self.assertRaises(ValueError):operations(cache,[log])

    def test_memory_window_includes_external_allocations_and_every_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'memory.jsonl'
            def row(t,a,b):return json.dumps(dict(unix_seconds=t,devices=[dict(uuid='a',used_bytes=a,total_bytes=100),dict(uuid='b',used_bytes=b,total_bytes=100)]))+'\n'
            path.write_text(row(0,99,99)+row(1,10,20)+row(2,30,15)+row(3,90,90))
            result=memory_summary(path,.5,2.5,2,10)
            self.assertEqual(result['peak_bytes_per_rank'],[30,20])
            self.assertEqual(result['samples'],2)
            self.assertEqual(result['maximum_observed_gap_seconds'],1)
            with self.assertRaises(ValueError):memory_summary(path,.5,2.5,1,10)
            with self.assertRaises(ValueError):memory_summary(path,4,5,2,10)

    def test_trace_window_preserves_partial_records_without_reading_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.jsonl';path.write_bytes(b'{"sequence":0}\n{"sequ')
            start=complete_offset(path)
            self.assertEqual(read_window(path,start)[0],[])
            with path.open('ab') as f:f.write(b'ence":1}\n{"sequence":2}\n')
            rows,data,end=read_window(path,start)
            self.assertEqual(rows,[{'sequence':1},{'sequence':2}])
            self.assertNotIn(b'"sequence":0',data)
            self.assertEqual(end,path.stat().st_size)
            path.write_bytes(b'')
            with self.assertRaises(ValueError):read_window(path,start)

    def test_concrete_profiles_preserve_defaults_and_separate_package_root(self):
        config=dict(host=dict(source='/data/src',build='/data/build',checkpoint='/data/model',
            controller_python='/data/venv/bin/python',shm_size='8g',docker_gpus='discovered-gpus',
            mounts=['type=bind,src=/data,dst=/data'],url='http://127.0.0.1:12345',port=12345,bind_host='127.0.0.1',
            native_package='/data/packages/tp{tp}/sm90/model',native_artifacts='/data/packages/tp{tp}',
            matched_native_args=['--max-running-requests','64'],matched_upstream_args=['--max-running-requests','64'],
            default_upstream_args=['--random-seed','1234'],prepare=['prepare'],restore=['restore'],
            startup_timeout_seconds=1800,cell_timeout_seconds=7200,
            environments={name:dict(image=name+'@sha256:hash',variables={'CUDA_VISIBLE_DEVICES':'{devices}'})
                for name in ('native','pinned','latest')}))
        result=build(config)
        native=result['engine_profiles']['native']
        command=native['server_launch']
        self.assertIn('QVAC_GRID_TRITON_COMPILE_SCRIPT=/data/src/tools/aot/triton_compile_sidecar.py',command)
        self.assertEqual(command[command.index('--artifacts')+1],'/data/packages/tp{tp}')
        self.assertIn('/data/packages/tp{tp}/sm90/model/manifest.json',native['fixed_launch'])
        self.assertIn('--max-running-requests',result['engine_profiles']['pinned-matched']['server_launch'])
        self.assertNotIn('--max-running-requests',result['engine_profiles']['pinned-default']['server_launch'])
        self.assertTrue(all('disable' not in part for part in result['engine_profiles']['latest-default']['server_launch']))
        for engine,profile in result['engine_profiles'].items():
            self.assertEqual(result['executor']['engines'][engine]['supported_suites'],['fixed'])
            self.assertNotIn('trace_glob',profile)
            self.assertNotIn('settings_file',profile)
            self.assertNotIn('settings_glob',profile)
            self.assertFalse(any('TRACE' in part for part in profile['server_launch']))

    def test_autotune_probe_rejects_missing_candidates_or_bad_timestamps(self):
        complete='TACTIC_OK 0 0.1\nTACTIC_OK 1 0.2\nAUTOTUNE_OK (128, 256)\n'
        self.assertEqual(verdict(complete,2,0)['status'],'pass')
        for log,count,code in ((complete,3,0),(complete,2,1),(complete.replace('0.2','-0.2'),2,0),
                               (complete.replace('0.2','nan'),2,0),(complete.replace('AUTOTUNE_OK','FAILED'),2,0)):
            self.assertEqual(verdict(log,count,code)['status'],'fail')

    def test_autotune_requires_pass_and_unchanged_raw_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw=root/'raw';raw.write_text('all tactics passed')
            record=root/'validation.json'
            def entry(status='pass',complete=True):
                record.write_text(json.dumps(dict(status=status,complete_candidate_set=complete,
                    raw_files=[dict(path=str(raw),sha256=sha256(raw))])))
                return dict(path=str(record),sha256=sha256(record))
            self.assertEqual(autotune_evidence(entry())['status'],'pass')
            for value in (entry('fail'),entry(complete=False),None):
                with self.assertRaises((ValueError,KeyError)):autotune_evidence(value)
            value=entry();raw.write_text('modified')
            with self.assertRaisesRegex(ValueError,'raw evidence changed'):autotune_evidence(value)
            value=entry();record.write_text('{}')
            with self.assertRaisesRegex(ValueError,'record changed'):autotune_evidence(value)

    def test_settings_are_observed_and_defaults_are_recorded_separately(self):
        self.assertEqual(matched_settings({'capacity':4},{'capacity':4}),[])
        self.assertTrue(matched_settings({'capacity':3},{'capacity':4}))
        self.assertTrue(matched_settings({'other':4},{'capacity':4}))
        self.assertEqual(matched_settings({'capacity':3},{'capacity':4},True),[])
        with self.assertRaises(ValueError):matched_settings({}, {}, True)

    def test_last_decode_on_every_rank_is_required(self):
        trace=dict(events=[dict(payload=dict(rid=['a','b']))])
        prefill=dict(mode='prefill',request_ids=['a','b'])
        decode=dict(mode='decode',request_ids=['a','b'])
        self.assertFalse(completed_forwards(trace,[[prefill],[prefill]],3))
        self.assertFalse(completed_forwards(trace,[[prefill,decode,decode],[prefill,decode]],3))
        self.assertTrue(completed_forwards(trace,[[prefill,decode,decode],[prefill,decode,decode]],3))
        self.assertTrue(completed_forwards(trace,[[prefill,decode,decode,decode]],3))

    def test_fixed_summary_excludes_seed_and_warmup_and_checks_ranks(self):
        base=dict(input_ids=[1],positions=[0],out_cache_loc=[1],state_slots=[1],
                  sequence_lengths=[1],prefix_lengths=[0],extend_lengths=[1],
                  real_batch=1,padded_batch=1,padded_tokens=1)
        steps=[dict(base,decode=False,seed_prefix=True),dict(base,decode=False,seed_prefix=False),
               dict(base,decode=True,seed_prefix=False)]
        fixture=dict(job=dict(input_ids=[[1]],warmups=5,repetitions=30,resident_prefix_tokens=1),steps=steps)
        rows=[]
        for iteration in range(-1,35):
            for step in range(3):
                rows.append(dict(iteration=iteration,step=step,forward_ms=100000 if iteration<5 or step==0 else 2,
                    autotune_profiles=2 if iteration<5 else 0,
                    timing_backend='flashinfer_globaltimer',shape_sha256=str(step),cuda_graph_replays=1,optimized_collectives={'flashinfer':2}))
            rows.append(dict(kind='iteration',iteration=iteration,peak_allocated_bytes=1024))
        result=summarize(fixture,[rows,rows],False)
        self.assertEqual(result['errors'],[])
        self.assertEqual(result['metrics']['ttft']['p50'],.002)
        self.assertEqual(result['metrics']['e2e']['p99'],.004)
        self.assertAlmostEqual(result['metrics']['decode_forward_tokens_per_second'],500)
        self.assertEqual(result['metrics']['peak_gpu_bytes_per_rank'],[1024,1024])
        profiling=[dict(r) for r in rows];profiling[-2]['autotune_profiles']=1
        self.assertIn('autotuning occurred during measured forwards',summarize(fixture,[rows,profiling],False)['errors'])
        profiling[-2]['autotune_profiles']=None
        self.assertIn('missing autotune profiling observations',summarize(fixture,[rows,profiling],False)['errors'])
        broken=[dict(r) for r in rows];broken[-2]['shape_sha256']='changed'
        self.assertIn('rank computational shapes differ',summarize(fixture,[rows,broken],False)['errors'])
        self.assertIn('missing or reordered fixed forwards',summarize(fixture,[rows[:-2],rows[:-2]],False)['errors'])

    def test_warmups_must_complete_requested_outputs(self):
        validate_warmup([dict(output_ids=[1,2])]*4,4,2)
        with self.assertRaises(ValueError):validate_warmup([dict(output_ids=[1,2])]*3,4,2)
        with self.assertRaises(ValueError):validate_warmup(dict(output_ids=[1]),1,2)

if __name__=='__main__':unittest.main()
