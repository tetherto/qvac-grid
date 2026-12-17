"""CI must not turn omissions, skips or malformed reports into green checks."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[2] / 'tools/ci/run.py'
spec = importlib.util.spec_from_file_location('ci_runner', path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class InventoryTests(unittest.TestCase):
    def test_exact_inventory(self):
        self.assertEqual(runner.check_inventory({'tests': [{'name': 'a'}]}, ['a']), ['a'])

    def test_missing_extra_duplicate_and_disabled_fail(self):
        for tests in ([], [{'name': 'b'}], [{'name': 'a'}, {'name': 'b'}],
                      [{'name': 'a'}, {'name': 'a'}],
                      [{'name': 'a', 'properties': [{'name': 'DISABLED', 'value': True}]}]):
            with self.subTest(tests=tests), self.assertRaises(ValueError):
                runner.check_inventory({'tests': tests}, ['a'])

    def report(self, cases):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'results.xml'
            path.write_text('<testsuite>'+cases+'</testsuite>')
            return runner.check_results(path, ['a'])

    def test_passed_report(self):
        self.assertEqual(self.report('<testcase name="a" status="run"/>'), 1)

    def test_skipped_failed_missing_duplicate_results_fail(self):
        for cases in ('', '<testcase name="b"/>',
                      '<testcase name="a"><skipped/></testcase>',
                      '<testcase name="a"><failure/></testcase>',
                      '<testcase name="a"><error/></testcase>',
                      '<testcase name="a" status="notrun"/>',
                      '<testcase name="a"/><testcase name="a"/>'):
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                self.report(cases)


class PackagePreflightTests(unittest.TestCase):
    def test_uses_configured_prepared_templates(self):
        spec = importlib.util.spec_from_file_location('ci_preflight', path.with_name('preflight.py'))
        preflight = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preflight)
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp)/'prepared templates'
            prepared.mkdir()
            self.assertEqual(preflight.configured_templates(
                f'QVAC_GRID_PACKAGE_TEMPLATE_DIR:PATH={prepared}\n'), prepared.resolve())
        with self.assertRaises(ValueError):
            preflight.configured_templates('')

    def test_pin_must_match_compiled_receipt(self):
        preflight_path = path.with_name('preflight.py')
        spec = importlib.util.spec_from_file_location('ci_preflight', preflight_path)
        preflight = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preflight)
        preflight.check_package_pin({'upstream_sglang_commit': 'current'},
                                    {'dependencies': {'sglang': 'current'}})
        for receipt in ({}, {'dependencies': {'sglang': 'old'}}):
            with self.subTest(receipt=receipt), self.assertRaises(ValueError):
                preflight.check_package_pin({'upstream_sglang_commit': 'current'}, receipt)


class GpuProfileTests(unittest.TestCase):
    def test_architecture_and_serial_execution(self):
        with patch.dict(sys.modules, {'run': runner}):
            spec = importlib.util.spec_from_file_location('ci_profile', path.with_name('run_profile.py'))
            profile_runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(profile_runner)
        profiles = json.loads(path.with_name('profiles.json').read_text())
        self.assertEqual(profile_runner.profile_parallelism(profiles['full-cpu-core'], '', 4), 4)
        for name, profile in profiles.items():
            if 'cuda_arch' not in profile:
                continue
            with self.subTest(name=name):
                cache = f'QVAC_GRID_CUDA_ARCH:STRING={profile["cuda_arch"]}\n'
                self.assertEqual(profile_runner.profile_parallelism(profile, cache, 4), 1)
                with self.assertRaises(ValueError):
                    profile_runner.profile_parallelism(profile, 'QVAC_GRID_CUDA_ARCH:STRING=103a\n', 4)


if __name__ == '__main__':
    unittest.main()
