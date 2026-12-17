import importlib.util
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parents[2]/"tools/benchmark"))
import run_campaign as controller

spec = importlib.util.spec_from_file_location('campaign', Path(__file__).parents[2] / 'tools/benchmark/qualification_campaign.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class CampaignTest(unittest.TestCase):
    def test_failed_adapter_still_stops_restores_and_writes_unqualified_report(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cell=next(m.matrix())
            config={k:'a'*40 for k in ('native_revision','pinned_revision','latest_revision',
                'checkpoint_revision','corpus_sha256','resolved_settings','images','dependency_inventory_sha256')}
            config['executor']=dict(prepare=['prepare'],restore=['restore'],startup_timeout_seconds=10,cell_timeout_seconds=10,
                engines={cell['engine']:dict(start=['start'],stop=['stop'],cell=['cell'])})
            m.initialize(root,config,[cell['id']]);calls=[]
            def command(argv,directory,name,timeout):
                calls.append(name);return dict(returncode=7 if name=='cell' else 0,command=argv)
            with patch.object(controller,'run_command',side_effect=command):controller.run(root)
            self.assertEqual(calls[-2:],['final-stop','restore'])
            self.assertEqual(m.status(root)['cells']['completed_unqualified'],1)
            self.assertEqual(len(list(root.glob('controller-*/comparison.json'))),1)

    def test_fixed_adapter_rejects_http_before_preparation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cell=next(c for c in m.matrix() if c['suite']=='http-batch')
            config={k:'a'*40 for k in ('native_revision','pinned_revision','latest_revision',
                'checkpoint_revision','corpus_sha256','resolved_settings','images','dependency_inventory_sha256')}
            config['executor']=dict(engines={cell['engine']:dict(
                supported_suites=['fixed'],start=['start'],stop=['stop'],cell=['cell'])})
            m.initialize(root,config,[cell['id']])
            with patch.object(controller,'run_command') as command:
                with self.assertRaisesRegex(ValueError,'does not support requested suites'):
                    controller.run(root)
                command.assert_not_called()
            self.assertFalse((root/'attempts').exists())

    def test_matrix_and_rotation(self):
        cells = list(m.matrix())
        self.assertEqual(len(cells), 3 * 2 * 5 * 3 * 7 * 4 * 3)
        self.assertEqual(len({c['id'] for c in cells}), len(cells))
        self.assertEqual({c['size'] for c in cells}, set(m.SIZES))
        first = [next(c for c in cells if c['round'] == r)['engine'] for r in range(3)]
        self.assertEqual(first, list(m.ENGINES[:3]))

    def test_no_overwrite_or_selective_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = {k: 'a' * 40 for k in ['native_revision', 'pinned_revision', 'latest_revision',
                'checkpoint_revision', 'corpus_sha256', 'resolved_settings', 'images', 'dependency_inventory_sha256']}
            plan = m.initialize(root, config)
            cell = plan['cells'][0]
            m.record(root, cell['id'], {'status': 'failed', 'error': 'out of memory'})
            with self.assertRaises(FileExistsError): m.record(root, cell['id'], {'status': 'completed'})
            self.assertEqual(m.status(root)['cells']['completed_unqualified'], 1)
            self.assertEqual(m.status(root)['verdict'], 'unqualified')
            with self.assertRaises(FileExistsError): m.initialize(root, config)

    def test_diagnostic_subset_cannot_be_qualified(self):
        with tempfile.TemporaryDirectory() as d:
            config={k:'a'*40 for k in ('native_revision','pinned_revision','latest_revision',
                'checkpoint_revision','corpus_sha256','resolved_settings','images','dependency_inventory_sha256')}
            cell=next(m.matrix());root=Path(d)
            plan=m.initialize(root,config,[cell['id']])
            self.assertEqual(len(plan['cells']),1)
            result=m.record(root,cell['id'],dict(status='completed'))
            self.assertIn('diagnostic campaign cannot qualify performance',result['qualification_errors'])
            self.assertEqual(m.compare(root)['verdict'],'unqualified')

    def test_interrupted_attempt_becomes_failure_without_retry(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            config={k:'a'*40 for k in ('native_revision','pinned_revision','latest_revision',
                'checkpoint_revision','corpus_sha256','resolved_settings','images','dependency_inventory_sha256')}
            plan=m.initialize(root,config);cell=plan['cells'][0]
            (root/'attempts'/cell['id']).mkdir(parents=True)
            self.assertTrue(controller.finalize_interrupted(root,cell))
            self.assertFalse(controller.finalize_interrupted(root,cell))
            self.assertEqual(m.status(root)['cells']['completed_unqualified'],1)

    def test_command_failure_and_raw_output_are_retained(self):
        with tempfile.TemporaryDirectory() as d:
            result=controller.run_command([sys.executable,'-c','print("failure evidence");raise SystemExit(7)'],Path(d),'attempt',10)
            self.assertEqual(result['returncode'],7)
            self.assertIn('failure evidence',(Path(d)/'attempt.log').read_text())
            with self.assertRaises(FileExistsError):
                controller.run_command([sys.executable,'-c','pass'],Path(d),'attempt',10)

    def test_incomplete_data_cannot_qualify(self):
        errors = m.validate_evidence(next(m.matrix()), {'status': 'completed', 'repetitions': 3})
        self.assertIn('fewer than 30 repetitions', errors)
        self.assertIn('no decode graph replay evidence', errors)
        self.assertIn('compiler outputs during measurement are unqualified', errors)
        self.assertIn('FlashInfer model-shape tuning coverage unqualified', errors)

    def test_uncertainty_not_a_pass(self):
        self.assertEqual(m.bootstrap_ratio([1, 2, 3], [2, 2, 2], True, draws=1000)['verdict'], 'inconclusive')
        self.assertEqual(m.bootstrap_ratio([3, 3, 3], [2, 2, 2], True, draws=1000)['verdict'], 'pass')
        self.assertEqual(m.bootstrap_ratio([3, 3, 3], [2, 2, 2], False, draws=1000)['verdict'], 'regression')

    def test_invalid_metrics_cannot_qualify(self):
        cell = next(m.matrix()) | {'tp': 2}
        result = dict(status='completed', metrics={
            'ttft': {'p50': 1}, 'itl': {'p50': float('nan')},
            'e2e': {'p50': 1}, 'peak_gpu_bytes_per_rank': [1024]})
        errors = m.validate_evidence(cell, result)
        self.assertIn('non-positive or non-finite metric', errors)
        self.assertIn('peak memory must include every TP rank', errors)
        self.assertIn('incomplete percentiles for ttft', errors)

unittest.main()
