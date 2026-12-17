#!/usr/bin/env python3
"""Exercise FlashInfer's autotuner cache save/load/search boundary without a GPU.

The FlashInfer release that kernels/specs/flashinfer_jit_modules.json names
persists each winner's profiling policy (CUDA graph replay count and L2 cache
policy) in its config entry and, in tuning mode, reuses an entry only for the
same policy. Environments with another FlashInfer release are skipped.
"""
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
try:
    fi = importlib.import_module('flashinfer.autotuner.autotuner')
except ImportError:
    print('QVAC_GRID_TEST_SKIPPED: FlashInfer reference dependency is unavailable')
    sys.exit(0)
PINNED = json.loads((ROOT / 'kernels/specs/flashinfer_jit_modules.json').read_text())['flashinfer_version']
if importlib.metadata.version('flashinfer-python') != PINNED:
    print(f'QVAC_GRID_TEST_SKIPPED: requires the pinned flashinfer-python {PINNED}')
    sys.exit(0)


class Runner(fi.TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return [7, 9]

    def forward(self, inputs, tactic=-1, **kwargs):
        raise AssertionError('cache transport tests must not execute kernels')

    def validate_tactic(self, inputs, tactic):
        return tactic in self.get_valid_tactics(inputs, None)


class Persistence(unittest.TestCase):
    def setUp(self):
        # AutoTuner may compile a timer merely on construction on a CC GPU.
        # These CPU tests exercise cache transport and never profile a kernel;
        # the separate restart test covers the real timer and GPU execution.
        timer = patch.object(fi, 'get_globaltimer_kernel', return_value=None)
        timer.start()
        self.addCleanup(timer.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'cache.json'
        self.runner = Runner()
        self.shapes = ((16, 128),)
        self.cold = fi.TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True)
        self.hot = fi.TuningConfig(use_cuda_graph=True, use_cold_l2_cache=False)
        self.key = fi.AutoTuner._get_cache_key('policy_test', self.runner, self.shapes, self.cold)
        metadata = patch.object(fi, '_collect_metadata', return_value={'gpu': 'test',
            'flashinfer_version': 'test', 'cuda_version': 'test', 'cublas_version': 'test',
            'cudnn_version': 'test', 'cudnn_frontend_version': 'test'})
        metadata.start()
        self.addCleanup(metadata.stop)

    def save(self, policy=True):
        tuner = fi.AutoTuner()
        tuner.profiling_cache[self.key] = (7, None)
        if policy:
            # Live-tuning provenance; save_configs writes it as the entry's
            # third element.
            tuner._profiling_cache_policies[(None, self.key)] = tuner._profiling_policy(self.cold)
        tuner.save_configs(str(self.path))

    def load(self):
        tuner = fi.AutoTuner()
        self.assertTrue(tuner.load_configs(str(self.path)))
        tuner.is_tuning_mode = True
        return tuner

    def hit(self, tuner, config):
        return tuner.search_cache('policy_test', [self.runner], self.shapes, config)[0]

    def test_cold_survives_new_instance_and_resave(self):
        self.save()
        tuner = self.load()
        self.assertTrue(self.hit(tuner, self.cold))
        self.assertFalse(self.hit(tuner, self.hot))
        tuner.save_configs(str(self.path))
        self.assertTrue(self.hit(self.load(), self.cold))

    def test_legacy_does_not_claim_cold_measurements(self):
        self.save(policy=False)
        self.assertFalse(self.hit(self.load(), self.cold))
        self.assertTrue(self.hit(self.load(), self.hot))

    def test_policy_is_stored_with_its_winner(self):
        self.save()
        entry = json.loads(self.path.read_text())[self.key.file_key]
        self.assertEqual(entry[:2], ['Runner', 7])
        self.assertEqual(tuple(entry[2]), fi.AutoTuner._profiling_policy(self.cold))

    def test_invalid_tactic_is_still_rejected(self):
        self.save()
        data = json.loads(self.path.read_text())
        data[self.key.file_key][1] = 123
        self.path.write_text(json.dumps(data))
        self.assertFalse(self.hit(self.load(), self.cold))

    def test_replay_count_is_part_of_policy(self):
        self.save()
        different = fi.TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True,
                                    cuda_graph_profile_replays=2)
        self.assertFalse(self.hit(self.load(), different))

    def test_outside_tuning_keeps_upstream_selection(self):
        self.save()
        tuner = self.load()
        tuner.is_tuning_mode = False
        self.assertTrue(self.hit(tuner, self.hot))


if __name__ == '__main__':
    unittest.main()
