"""Preparation snapshots must reject stale data and survive later builds."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/aot'))
import stage_reference_data as staging


class StageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.package = self.root / 'package'
        self.package.mkdir()
        data = self.package / 'abi.json'
        data.write_text('{}')
        self.manifest = dict(preparation_only=True, upstream_sglang_commit='target',
                             reference_revision='old', kernels=[], data_files=[dict(
                                 file=data.name, bytes=data.stat().st_size, sha256=staging.digest(data))])
        self.save_manifest()
        self.recording = self.root / 'recording'
        self.recording.mkdir()
        path = self.recording / 'triton_tuning.json'
        path.write_text('{}')
        self.receipt = dict(status='pass', source=dict(revision='target'),
                            identity_sha256='identity',
                            files=[dict(path=str(path), sha256=staging.digest(path))])
        self.save_receipt()

    def save_manifest(self):
        (self.package / 'manifest.json').write_text(json.dumps(self.manifest))

    def save_receipt(self):
        (self.recording / 'receipt.json').write_text(json.dumps(self.receipt))

    def stage(self):
        return staging.stage(self.package, self.root / 'output', 'target', [self.recording])

    def test_snapshot_keeps_old_qualification_and_survives_incremental_build(self):
        result = self.stage()
        output = self.root / 'output'
        self.assertEqual(result['reference_revision'], 'old')
        (self.package / 'abi.json').write_text('{"new": true}')
        manifest = json.loads((output / 'manifest.json').read_text())
        staging.verify(output, manifest)
        self.assertEqual(manifest['reference_data_revisions']['target-reference-recordings.json'], 'target')
        self.assertNotEqual((output / 'abi.json').stat().st_ino, (self.package / 'abi.json').stat().st_ino)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.stage()

    def test_stale_package_is_rejected_before_copy(self):
        (self.package / 'abi.json').write_text('changed by incremental build')
        with self.assertRaisesRegex(ValueError, 'package hash/size mismatch'):
            self.stage()
        self.assertFalse((self.root / 'output').exists())

    def test_tampered_capture_is_rejected(self):
        (self.recording / 'triton_tuning.json').write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'recording hash mismatch'):
            self.stage()

    def test_wrong_oracle_is_rejected(self):
        self.receipt['source']['revision'] = 'old'
        self.save_receipt()
        with self.assertRaisesRegex(ValueError, 'revision/status mismatch'):
            self.stage()

    def test_production_package_is_rejected(self):
        self.manifest['preparation_only'] = False
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'preparation package'):
            self.stage()

    def test_shared_kernels_are_verified_and_copied_into_the_output(self):
        # A whole-target build stores kernels several packages list once, in
        # <target>/_shared/<sha256>/ (tools/aot/package_layout.py).
        target = self.root / 'sm103'
        target.mkdir()
        self.package = self.package.rename(target / 'package')
        content = b'shared kernel'
        sha256 = hashlib.sha256(content).hexdigest()
        stored = target / '_shared' / sha256 / 'k.so'
        stored.parent.mkdir(parents=True)
        stored.write_bytes(content)
        self.manifest['kernels'] = [dict(file='k.so', sha256=sha256, bytes=len(content), shared=True)]
        self.save_manifest()
        self.stage()
        output = self.root / 'output'
        manifest = json.loads((output / 'manifest.json').read_text())
        self.assertNotIn('shared', manifest['kernels'][0])
        self.assertEqual((output / 'k.so').read_bytes(), content)
        staging.verify(output, manifest)

        shutil.rmtree(output)
        stored.write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'package hash/size mismatch'):
            self.stage()
        self.assertFalse(output.exists())

    def test_manifest_cannot_escape_package(self):
        self.manifest['data_files'][0]['file'] = '../outside'
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'outside package'):
            self.stage()


if __name__ == '__main__':
    unittest.main()
