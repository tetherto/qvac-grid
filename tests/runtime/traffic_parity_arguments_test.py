#!/usr/bin/env python3
"""Parity launches must carry resolved upstream scheduling settings."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/upstream_reference'))
from traffic_parity import matched_native_args
from drive_traffic import generate_batch


class MatchedArguments(unittest.TestCase):
    def test_atomic_batch_preserves_rows_in_one_request(self):
        responses = [{'output_ids': [j]} for j in range(47)]
        with patch('drive_traffic.post', return_value=responses) as post:
            self.assertEqual(generate_batch('http://test', 47, 'atomic'),
                             [[j] for j in range(47)])
        post.assert_called_once()
        base, endpoint, payload = post.call_args.args
        self.assertEqual((base, endpoint), ('http://test', '/generate'))
        self.assertEqual(payload['sampling_params'], {'temperature': 0, 'max_new_tokens': 24})
        self.assertEqual(payload['input_ids'][45], [9464] * 77)
        self.assertEqual(len(payload['input_ids']), 47)

    def test_resolved_pool_and_zero_interval(self):
        info = {'max_mamba_cache_size': 100, 'prefill_decode_interval': 0,
                'internal_states': [{'max_mamba_cache_size': 237}]}
        self.assertEqual(matched_native_args(info, []),
                         ['--max-mamba-cache-size', '237', '--prefill-decode-interval', '0'])

    def test_explicit_values_are_retained(self):
        supplied = ['--max-mamba-cache-size=99', '--prefill-decode-interval', '1']
        self.assertEqual(matched_native_args({'max_mamba_cache_size': 237,
                                              'prefill_decode_interval': 0}, supplied), supplied)

    def test_missing_fields_are_not_invented(self):
        self.assertEqual(matched_native_args({}, []), [])

    def test_effective_kv_capacity(self):
        info = {'max_total_tokens': None, 'max_total_num_tokens': 265728}
        self.assertEqual(matched_native_args(info, []), ['--max-total-tokens', '265728'])
        info['internal_states'] = [{'max_total_num_tokens': 131072}]
        self.assertEqual(matched_native_args(info, []), ['--max-total-tokens', '131072'])
        for supplied in (['--max-total-tokens', '1024'], ['--max-total-tokens=1024']):
            self.assertEqual(matched_native_args(info, supplied), supplied)
        for value in (None, 0, -1):
            self.assertEqual(matched_native_args({'max_total_num_tokens': value}, []), [])

    def test_input_is_not_mutated(self):
        supplied = ['--disable-cuda-graph']
        result = matched_native_args({'prefill_decode_interval': 2}, supplied)
        self.assertEqual(supplied, ['--disable-cuda-graph'])
        self.assertEqual(result[-2:], ['--prefill-decode-interval', '2'])


if __name__ == '__main__':
    unittest.main()
