#!/usr/bin/env python3
"""Protect qualification against latency/memory regressions and unequal inputs."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

path=Path(__file__).resolve().parents[2]/'tools/benchmark/benchmark_gate_http.py'
spec=importlib.util.spec_from_file_location('gate_http',path)
gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)

class GateTest(unittest.TestCase):
    def setUp(self):
        self.report=dict(workload=dict(prompt_tokens=10000,generated_tokens=1000,
            sampling='greedy',ignore_eos=True,warmups=1,measured_repeats=3,concurrency=1),
            prompt_sha256=['prompt'],correctness=dict(passed=True,output_sha256=[['output']]*3),
            metrics=dict(median_prefill_tokens_per_second=100,median_decode_tokens_per_second=50,
                         ttft=dict(p50=.1,p95=.2,p99=.3),itl=dict(p50=.02,p95=.03,p99=.04),
                         e2e=dict(p50=2,p95=3,p99=4)),peak_gpu_memory_mib={'7':1000})
    def compare(self, candidate):
        with patch.object(Path,'read_text',return_value=json.dumps(self.report)):
            return gate.compare(candidate,Path('reference.json'))
    def test_equal_passes(self):self.assertTrue(self.compare(self.report)['passed'])
    def test_each_regression_fails(self):
        for metric in ('ttft','itl','e2e'):
            for percentile in ('p50','p95','p99'):
                candidate=copy.deepcopy(self.report);candidate['metrics'][metric][percentile]*=1.01
                self.assertFalse(self.compare(candidate)['passed'])
        for metric in ('median_prefill_tokens_per_second','median_decode_tokens_per_second'):
            candidate=copy.deepcopy(self.report);candidate['metrics'][metric]*=.99
            self.assertFalse(self.compare(candidate)['passed'])
        candidate=copy.deepcopy(self.report);candidate['peak_gpu_memory_mib']['7']=1001
        self.assertFalse(self.compare(candidate)['passed'])
    def test_correctness_and_input_mismatch(self):
        candidate=copy.deepcopy(self.report);candidate['correctness']['output_sha256'][0]=['wrong']
        self.assertFalse(self.compare(candidate)['passed'])
        candidate=copy.deepcopy(self.report);candidate['prompt_sha256']=['wrong']
        with self.assertRaises(ValueError):self.compare(candidate)
    def test_missing_memory_rejected(self):
        candidate=copy.deepcopy(self.report);candidate['peak_gpu_memory_mib']={}
        with self.assertRaises(ValueError):self.compare(candidate)
        self.report['peak_gpu_memory_mib']={}
        with self.assertRaises(ValueError):self.compare(candidate)
        self.report['peak_gpu_memory_mib']={'7':0}
        candidate['peak_gpu_memory_mib']={'7':0}
        with self.assertRaises(ValueError):self.compare(candidate)
    def test_quantiles(self):self.assertEqual(gate.quantiles([1,3,2])['p50'],2)

if __name__=='__main__':unittest.main()
