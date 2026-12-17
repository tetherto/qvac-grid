"""A cache parity check must compare corresponding upstream execution phases."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).parents[2] / 'tools/upstream_reference'))
import batched_prefix_cache_serving as parity
import prefix_cache_serving as lifecycle


def fixture():
    result = dict(status='completed', request=dict(input_ids=[[4, 5, 6]],
        sampling_params=dict(temperature=0, max_new_tokens=1)), cases=[])
    for phase, token, hits in [('cold', 10, 0), ('cached', 11, 2), ('after_flush', 10, 0)]:
        result['cases'].append(dict(name=phase+'/0', input_ids=[4, 5, 6], output_ids=[token],
                                   logprobs=[[-0.1, token, None]], cached_tokens=hits))
    return result


class BatchedPrefixParity(unittest.TestCase):
    def test_upstream_phase_parity_does_not_require_cold_cached_equality(self):
        expected = fixture()
        result = parity.compare(expected, copy.deepcopy(expected))
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(result['native_observations']['cold_cached_equal'], [False])

    def test_changed_cached_token_or_logprob_fails(self):
        expected = fixture()
        for key, value in [('output_ids', [12]), ('logprobs', [[-0.2, 11, None]])]:
            actual = copy.deepcopy(expected)
            actual['cases'][1][key] = value
            if key == 'output_ids':
                actual['cases'][1]['logprobs'][0][1] = 12
            self.assertEqual(parity.compare(expected, actual)['status'], 'fail')

    def test_missing_hits_flush_or_rows_cannot_pass(self):
        for row, hits in [(1, 0), (0, 2), (2, 2)]:
            actual = fixture(); actual['cases'][row]['cached_tokens'] = hits
            with self.assertRaises(ValueError):
                parity.compare(fixture(), actual)
        actual = fixture(); actual['cases'].pop()
        with self.assertRaises(ValueError):
            parity.compare(fixture(), actual)

    def test_nonfinite_logprobs_and_changed_sampling_fail(self):
        actual = fixture(); actual['cases'][1]['logprobs'][0][0] = float('nan')
        self.assertEqual(parity.compare(fixture(), actual)['status'], 'fail')
        actual = fixture(); actual['request']['sampling_params']['temperature'] = 1
        with self.assertRaises(ValueError):
            parity.compare(fixture(), actual)

    def test_failed_record_is_retained_and_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'result.json'
            with patch.object(parity, 'flush'), patch.object(parity, 'call', return_value=[]) as call:
                with self.assertRaises(ValueError):
                    parity.record('url', fixture()['request'], out)
                self.assertIn('"status": "fail"', out.read_text())
                with self.assertRaises(FileExistsError):
                    parity.record('url', fixture()['request'], out)
                self.assertEqual(call.call_count, 1)

    def test_flush_attempts_preserve_busy_response(self):
        attempts = []
        responses = [{'success': False}, {'success': True}]
        with patch.object(lifecycle, 'call', side_effect=responses), patch.object(lifecycle.time, 'sleep'):
            self.assertEqual(lifecycle.flush('url', attempts), responses[-1])
        self.assertEqual(attempts, responses)

    def test_execution_trace_keeps_split_and_chunk_shapes(self):
        actual = fixture()
        events = []
        for row in actual['cases']:
            row['request_id'] = row['name']
            events.append(dict(mode='prefill', request_ids=[row['name']], real_batch=1,
                padded_batch=1, real_tokens=3-row['cached_tokens'], padded_tokens=4,
                extend_lengths=[3-row['cached_tokens']], prefix_lengths=[row['cached_tokens']]))
        shapes = parity.execution_shapes(actual, events)
        self.assertEqual(shapes['cached'][0]['real_tokens'], 1)
        self.assertEqual(shapes['after_flush'][0]['rows'], ['after_flush/0'])
        with self.assertRaises(ValueError):
            parity.execution_shapes(actual, events[:-1])
        events[0]['request_ids'].append('unrelated')
        with self.assertRaises(ValueError):
            parity.execution_shapes(actual, events)

    def test_record_keeps_each_phase_and_request_identity(self):
        expected = fixture()
        responses = [[dict(output_ids=row['output_ids'], meta_info=dict(
            id=row['name'], output_token_logprobs=row['logprobs'],
            cached_tokens=row['cached_tokens']))] for row in expected['cases']]
        def flush(url, attempts):
            attempts.append({'success': True})
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(parity, 'flush', side_effect=flush), patch.object(parity, 'call', side_effect=responses):
                actual = parity.record('url', expected['request'], Path(directory) / 'record.json')
        self.assertEqual(parity.compare(expected, actual)['status'], 'pass')
        self.assertEqual([row['request_id'] for row in actual['cases']],
                         [row['name'] for row in expected['cases']])
        self.assertEqual(set(actual['flush_attempts']), {'cold', 'after_flush'})


if __name__ == '__main__':
    unittest.main()
