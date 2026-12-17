#!/usr/bin/env python3
"""Correctness evidence must stay immutable and cannot become performance evidence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/benchmark'))
import run_correctness_matrix as matrix
import run_http_correctness_matrix as http


class Matrix(unittest.TestCase):
    def test_complete_workload_product(self):
        rows = matrix.cells()
        self.assertEqual(len(rows), 84)
        self.assertEqual(len({row['key'] for row in rows}), 84)
        self.assertEqual({row['size'] for row in rows}, {1, 2, 4, 8, 16, 32, 64})
        self.assertEqual({(r['input_tokens'], r['output_tokens']) for r in rows},
                         {(128, 32), (1024, 256), (8192, 256), (32768, 512)})

    def test_results_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            matrix.save(path, {'status': 'fail'})
            with self.assertRaises(FileExistsError):
                matrix.save(path, {'status': 'pass'})
            self.assertEqual(json.loads(path.read_text()), {'status': 'fail'})

    def test_unstable_reference_cannot_qualify_matching_candidate(self):
        candidate = dict(status='pass', verdict={'greedy_tokens': 'pass'})
        result = matrix.qualify_reference(candidate, {'status': 'fail'})
        self.assertEqual(result['status'], 'unqualified')
        self.assertEqual(result['candidate_status'], 'pass')
        self.assertEqual(result['verdict'], candidate['verdict'])
        self.assertEqual(candidate['status'], 'pass')
        failed = matrix.qualify_reference({'status': 'fail'}, {'status': 'pass'})
        self.assertEqual(failed['status'], 'fail')

    def test_http_arrivals_and_cache_seeds_are_frozen(self):
        corpus = [dict(input_ids=[i] * 128) for i in range(192)]
        cell = dict(size=64, input_tokens=128, output_tokens=32,
                    cache='shared-prefix', key='test')
        events, seeds = http.requests(corpus, cell, 'http-trace')
        self.assertEqual((events, seeds), http.requests(corpus, cell, 'http-trace'))
        self.assertEqual(len(events), 128)
        self.assertEqual(len(seeds), 8)
        self.assertEqual(events[-1]['arrival_s'], 1.27)
        self.assertEqual(events[0]['payload']['input_ids'], [0] * 96 + [64] * 32)
        batch, _ = http.requests(corpus, cell, 'http-batch')
        self.assertEqual(len(batch), 1)
        self.assertEqual(len(batch[0]['payload']['input_ids']), 64)

    def test_http_requires_finite_aligned_logprobs(self):
        row = dict(event_id='0', index=0, output_ids=[3],
                   meta_info=dict(output_token_logprobs=[[-0.1, 3]], cached_tokens=0))
        self.assertEqual(http.response_rows(dict(requests=[row]))['0/0']['output_ids'], [3])
        row['meta_info']['output_token_logprobs'][0][1] = 4
        with self.assertRaisesRegex(ValueError, 'misaligned'):
            http.response_rows(dict(requests=[row]))
        row['meta_info']['output_token_logprobs'][0][1] = 3
        del row['meta_info']['cached_tokens']
        with self.assertRaisesRegex(ValueError, 'prefix-cache'):
            http.response_rows(dict(requests=[row]))

    def test_http_response_diagnostics_need_no_forward_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);corpus=root/'corpus.jsonl'
            corpus.write_text('{"input_ids":[1,2]}\n'*3)
            config=dict(corpus_path=str(corpus),corpus_sha256=matrix.sha(corpus),
                host=dict(device_sets={'1':'0','2':'0,1'}),engine_profiles={
                    name:dict(url='http://unused',server_launch=['launch','{server_name}'])
                    for name in ('pinned-matched','native')})
            cell=dict(size=1,input_tokens=2,output_tokens=1,cache='miss',key='cell')
            async def execute(url,events,stream,timeout):
                stream.write('{}\n')
            response=MagicMock();response.__enter__.return_value.status=200
            summary=dict(failures=[],requests=[dict(event_id='0',index=0,output_ids=[3],
                meta_info=dict(output_token_logprobs=[[-0.1,3]],cached_tokens=0))])
            with patch.object(http,'cells',return_value=[cell]), \
                 patch.object(http,'container_status',return_value={'Running':True}), \
                 patch.object(http.subprocess,'run'), \
                 patch.object(http.urllib.request,'urlopen',return_value=response), \
                 patch.object(http,'flush'), patch.object(http,'execute',side_effect=execute), \
                 patch.object(http,'summarize',return_value=summary):
                http.run(config,root/'run',['pinned-matched','native'])
            result=json.loads((root/'run/tp1/native/http-batch/cell/result.json').read_text())
            self.assertEqual(result['status'],'completed')
            self.assertEqual(result['response_differences'],[])
            self.assertTrue(result['output_ids_equal'])
            self.assertFalse(result['execution_observed'])
            self.assertFalse(result['performance_qualified'])
            self.assertNotIn('execution',result)
            self.assertNotIn('observed_shapes_equal',result)
            self.assertEqual(result['parity_verdict'],'unqualified: use controlled fixed-shape verdicts')

    def test_resume_requires_identical_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / 'corpus.jsonl'
            corpus.write_text('{"input_ids":[1]}\n')
            config = dict(corpus_path=str(corpus), corpus_sha256=matrix.sha(corpus))
            output = root / 'run'
            matrix.run(config, output, [])
            matrix.run(config, output, [])
            self.assertFalse(json.loads((output / 'plan.json').read_text())['performance_qualified'])
            with self.assertRaisesRegex(ValueError, 'frozen correctness plan differs'):
                matrix.run(dict(config, changed=True), output, [])
            selected = root / 'selected'
            matrix.run(config, selected, [], tp_sizes=[2])
            self.assertEqual(json.loads((selected / 'plan.json').read_text())['tp'], [2])
            with self.assertRaisesRegex(ValueError, 'unique positive'):
                matrix.run(config, root / 'invalid', [], tp_sizes=[1, 1])


if __name__ == '__main__':
    unittest.main()
