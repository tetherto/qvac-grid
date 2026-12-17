#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import reference_identity as identity


class ReferenceIdentityTest(unittest.TestCase):
    def test_collective_reference_rejects_silent_startup_fallbacks(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            log = run/'upstream/server.log'
            log.parent.mkdir()
            for warning in (
                    "Setup Custom allreduce failed with invalid literal for int(): 'GPU-uuid'",
                    'Failed to initialize FlashInfer workspace (backend=trtllm): AF_UNIX path too long.'):
                log.write_text(warning + '\nThe server is fired up and ready to roll!\n')
                with self.assertRaisesRegex(ValueError, 'collective initialization failed'):
                    identity.validate_collective_reference(run)

    def test_collective_reference_accepts_supported_transport_and_explicit_disable(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            log = run/'upstream/server.log'
            log.parent.mkdir()
            log.write_text('[MNNVL] FABRIC handles failed on this host; using POSIX file descriptors instead:\n'
                           'FlashInfer allreduce fusion is forcibly disabled via explicit flag.\n')
            identity.validate_collective_reference(run)

    def test_collective_reference_requires_startup_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'missing upstream collective startup log'):
                identity.validate_collective_reference(Path(directory))

    def test_compiler_binary_changes_invalidate_identity_with_same_version(self):
        with tempfile.TemporaryDirectory() as directory:
            compiler = Path(directory)/'compiler'
            compiler.write_bytes(b'first')
            with patch.object(identity.shutil, 'which', return_value=str(compiler)), patch.object(
                    identity.subprocess, 'check_output', return_value='same version'):
                first = identity.compiler_identity('compiler', {})
                compiler.write_bytes(b'second')
                self.assertNotEqual(first, identity.compiler_identity('compiler', {}))

    def test_gpu_lease_uses_physical_uuid_and_rejects_outside_claim(self):
        inventory = '0, GPU-aaa\n3, GPU-bbb\n5, GPU-ccc\n'
        env = dict(CUDA_VISIBLE_DEVICES='GPU-bbb,GPU-ccc')
        self.assertEqual(identity.leased_devices([5,3], env, inventory), 'GPU-ccc,GPU-bbb')
        with self.assertRaisesRegex(ValueError, 'outside'):
            identity.leased_devices([0], env, inventory)
        self.assertEqual(identity.leased_devices([3], {}, inventory), '3')

    def test_archive_checks_actual_blobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'a.py'
            source.write_bytes(b'pass\n')
            blob = hashlib.sha1(b'blob 5\0pass\n').hexdigest()
            manifest = root/'tree.txt'
            manifest.write_text(f'100644 blob {blob}\ta.py\n')
            result = identity.source_identity(root, 'target', manifest)
            self.assertEqual(result['files'], 1)
            source.write_text('fail\n')
            with self.assertRaisesRegex(ValueError, 'source blob differs'):
                identity.source_identity(root, 'target', manifest)

    def test_cache_separates_revision_source_wheel_toolchain_and_environment(self):
        base = dict(revision='P', source='a', wheel='b', nvcc='c', environment={})
        key = identity.cache_key(base, ['workload'])
        for field in base:
            self.assertNotEqual(key, identity.cache_key(dict(base, **{field:'changed'}), ['workload']))
        self.assertNotEqual(key, identity.cache_key(base, ['other workload']))
        self.assertEqual(key, identity.cache_key(dict(reversed(list(base.items()))), ['workload']))

    def test_wrong_installed_tree_is_rejected(self):
        with patch.object(identity, 'source_identity', return_value={}), patch.object(
                identity.subprocess, 'check_output', return_value=json.dumps(dict(sglang_path='/elsewhere/python/sglang/__init__.py'))):
            with self.assertRaisesRegex(ValueError, 'another source tree'):
                identity.collect('/python', Path('/source'), 'T')


if __name__ == '__main__':
    unittest.main()
