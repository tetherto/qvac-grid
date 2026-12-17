#!/usr/bin/env python3
"""Runtime recipes and cache integrity; no GPU or installed FlashInfer required."""
from contextlib import closing
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/aot'))
import flashinfer_runtime as fi
import assemble_package

class RuntimeRecipes(unittest.TestCase):
    def test_build_workspace_releases_jit_log_on_failure(self):
        logger = logging.Logger('flashinfer.jit')
        with tempfile.TemporaryDirectory() as tmp, closing(logging.FileHandler(Path(tmp) / 'external.log')) as external:
            logger.addHandler(external)
            with patch.dict(sys.modules, {'flashinfer.jit.core': SimpleNamespace(logger=logger)}):
                with self.assertRaisesRegex(ValueError, 'generator failed'), fi.build_workspace(tmp) as work:
                    jit_log = logging.FileHandler(work / 'flashinfer_jit.log')
                    logger.addHandler(jit_log)
                    raise ValueError('generator failed')
            self.assertFalse(work.exists())
            self.assertIsNone(jit_log.stream)
            self.assertEqual(logger.handlers, [external])
            self.assertFalse(external.stream.closed)

    def test_cubin_identity_and_cache_integrity(self):
        for name,checksum in (('/absolute','0'*64),('../outside','0'*64),('file','wrong')):
            with self.assertRaisesRegex(ValueError,'invalid FlashInfer cubin'):
                fi.fetch_cubin(name,checksum,'/unused')
        with tempfile.TemporaryDirectory() as tmp, patch.object(fi.importlib.metadata,'version',
                return_value=json.loads(fi.SPEC.read_text())['flashinfer_version']):
            root=Path(tmp)/'flashinfer/cubins';root.mkdir(parents=True)
            import hashlib
            data=b'upstream cubin';checksum=hashlib.sha256(data).hexdigest()
            binary=root/(checksum+'.cubin');binary.write_bytes(data)
            metadata=binary.with_suffix('.json')
            record=dict(name='upstream/file.cubin',sha256=checksum,loader_sha256='a'*64,
                flashinfer_version=json.loads(fi.SPEC.read_text())['flashinfer_version'])
            metadata.write_text(json.dumps(record))
            self.assertTrue(fi.fetch_cubin('upstream/file.cubin',checksum,tmp)['cached'])
            metadata.write_text(json.dumps(dict(record,sha256='wrong')))
            with self.assertRaisesRegex(RuntimeError,'provenance'):
                fi.fetch_cubin('upstream/file.cubin',checksum,tmp)
            metadata.write_text(json.dumps(record))
            binary.write_bytes(b'corrupt')
            with self.assertRaisesRegex(RuntimeError,'integrity'):
                fi.fetch_cubin('upstream/file.cubin',checksum,tmp)
        with self.assertRaisesRegex(ValueError,'outside the package templates'):
            fi.fetch_cubin('upstream/file.cubin','0'*64,ROOT/'kernels/packages/cache')
    def test_packages_ship_recipes_not_binaries(self):
        paths=sorted((ROOT/'kernels/packages').glob('*/*/manifest.json'))
        self.assertTrue(paths)
        for path in paths:
            manifest=json.loads(path.read_text())
            # Templates still at an older pin keep their original recipes, which
            # are no longer in the repository.
            if manifest['upstream_sglang_commit'] == assemble_package.PINNED_COMMIT:
                self.assertEqual(manifest['flashinfer_modules'],fi.runtime_records(path.parent.name,manifest['target']))
            self.assertTrue(manifest['triton_runtime_compile'])
            for record in manifest['kernels']:
                self.assertNotIn('flashinfer',record['file'].lower())
            for binary in path.parent.iterdir():
                if binary.suffix in ('.so','.cubin','.cu'):
                    self.assertNotIn('flashinfer',binary.name.lower())
    def test_assembly_excludes_flashinfer(self):
        for target in ('sm90','sm120','sm121'):
            for package in ('qwen4_exp','deepseek_v4_tp4','qwen3_5'):
                for name,_ in assemble_package.collect(package,target,target+'a'):
                    self.assertNotIn('flashinfer',name.lower())
    def test_recipe_identity_and_unsupported(self):
        spec=json.loads(fi.SPEC.read_text())
        _,original=fi.recipe(spec,'sampling','sm121')
        altered=json.loads(json.dumps(spec));altered['flashinfer_version']='different'
        self.assertNotEqual(original,fi.recipe(altered,'sampling','sm121')[1])
        altered=json.loads(json.dumps(spec));altered['cuda_architectures']['sm121']='12.1f'
        self.assertNotEqual(original,fi.recipe(altered,'sampling','sm121')[1])
        with self.assertRaises(ValueError):fi.recipe(spec,'missing','sm121')
        with self.assertRaises(ValueError):fi.recipe(spec,'sampling','sm42')
        # Fail before importing dependencies or touching the cache.
        with self.assertRaisesRegex(ValueError,'recipe hash'):
            fi.build('sampling',121,'wrong','/unused')
    def test_generator_templates_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'kernel.cu').write_text('cuda source')
            template=root/'kernel.cu.jinja';template.write_text('template one')
            initial=fi.source_inventory(root)
            self.assertIn('kernel.cu.jinja',initial)
            template.write_text('template two')
            self.assertNotEqual(fi.digest(initial),fi.digest(fi.source_inventory(root)))
            (root/'ignored.pyc').write_bytes(b'bytecode')
            self.assertNotIn('ignored.pyc',fi.source_inventory(root))
    def test_cache_outside_package_templates(self):
        with self.assertRaisesRegex(ValueError,'outside the package templates'):
            fi.build('sampling',103,'wrong',ROOT/'kernels/packages/cache')
        # An isolated target spec directory must not move this safety boundary.
        with tempfile.TemporaryDirectory() as tmp, patch.object(fi, 'SPEC', Path(tmp)/'target.json'):
            with self.assertRaisesRegex(ValueError,'outside the package templates'):
                fi.build('sampling',103,'wrong',ROOT/'kernels/packages/cache')
            with self.assertRaisesRegex(ValueError,'outside the package templates'):
                fi.fetch_cubin('upstream/file.cubin','0'*64,ROOT/'kernels/packages/cache')
    def test_integrity_and_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);entry=dict(abi_kind='tvm_ffi_safe_call',entrypoints=['symbol'])
            self.assertIsNone(fi.verify_cached(root,'key',entry))
            binary=root/'module.so';binary.write_bytes(b'example')
            record=dict(cache_key='key',path=str(binary),sha256=fi.sha(binary),symbols=['symbol'])
            (root/'module.json').write_text(json.dumps(record))
            self.assertTrue(fi.verify_cached(root,'key',entry)['cached'])
            # Container mount paths are not part of the kernel identity.
            record['path']='/another/container/module.so'
            (root/'module.json').write_text(json.dumps(record))
            self.assertEqual(fi.verify_cached(root,'key',entry)['path'],str(binary))
            with self.assertRaisesRegex(RuntimeError,'integrity'):fi.verify_cached(root,'different',entry)
            with self.assertRaisesRegex(RuntimeError,'entrypoints'):fi.verify_cached(root,'key',dict(entry,entrypoints=['absent']))
            binary.write_bytes(b'corrupt')
            with self.assertRaisesRegex(RuntimeError,'integrity'):fi.verify_cached(root,'key',entry)

if __name__=='__main__':unittest.main()
