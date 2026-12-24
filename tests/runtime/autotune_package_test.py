#!/usr/bin/env python3
"""A shared autotune cache must not change the package's selected backend."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/aot'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/upstream_reference'))
from clone_autotune_package import (add_device_table, add_moe_formats, package_flashinfer_rows,
                                    pinned_version)
from normalize_autotune import flashinfer_rows, flashinfer_moe_rows, triton_rows, trtllm_moe_rows


class PackageRunners(unittest.TestCase):
    def test_moe_keeps_shapes_and_full_runner_options(self):
        key = ("('trtllm::fused_moe::gemm1', 'MoERunner', "
               "((16, 128), (4, 256, 64), (0,), (4, 128, 64), (0,)), "
               "(torch.bfloat16, torch.uint8, torch.bfloat16, 2, 1, 1, 1, "
               "False, False, True, False, False, False, True, 3, False, False))")
        with patch.object(Path, 'read_text', return_value=json.dumps({
                '_metadata': {}, key: ['MoERunner', 7, ['l2_cache_policy', 'hot']]})):
            rows = flashinfer_moe_rows(Path('cache.json'))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['m_bucket'], 16)
        self.assertEqual(row['shapes'], [[128], [4,256,64], [0], [4,128,64], [0]])
        self.assertEqual(row['extras'], ['torch.bfloat16', 'torch.uint8', 'torch.bfloat16',
            '2', '1', '1', '1', 'False', 'False', 'True', 'False', 'False', 'False',
            'True', '3', 'False', 'False'])
        self.assertEqual(row['tactic'], 7)

    def test_flashinfer_profiling_signature_preserves_winner(self):
        key = "('fp4_gemm', 'CutlassFp4GemmRunner', ((64, 2560), (2560, 34816)), ())"
        winner = ['CutlassFp4GemmRunner', 6]
        results = []
        signature = ['cuda_graph_profile_replays', 1, 'l2_cache_policy', 'cold']
        statistics = dict(time_ms=.02, runner_up_ms=.03, margin=.5, candidates=100)
        for value in (winner, winner + [signature], winner + [signature, statistics]):
            with patch.object(Path, 'read_text', return_value=json.dumps({key: value})):
                results.append(flashinfer_rows(Path('cache.json')))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])
        self.assertEqual(results[1][0]['tactic'], 6)
        self.assertEqual(results[1][0]['k'], 5120)

    def test_flashinfer_bf16_gemm_entries_are_skipped(self):
        # FlashInfer 0.7.4 caches also time the CuTe DSL BF16 GEMMs; the pin
        # selects those from its own split-K tables.
        key = ("('bf16_gemm', 'CuteDSLWarpSplitKBf16Runner', ((1, 5120), (5120, 32), (0,), (0,), "
               "(-1, 32), (-1,)), ('torch.bfloat16', 'torch.bfloat16', False, True, 103))")
        value = ['CuteDSLWarpSplitKBf16Runner', [16, 8, 256, 16, 2]]
        with patch.object(Path, 'read_text', return_value=json.dumps({key: value})):
            self.assertEqual(flashinfer_rows(Path('cache.json')), [])

    def test_flashinfer_malformed_record_is_rejected(self):
        key = "('fp4_gemm', 'CutlassFp4GemmRunner', ((64, 2560), (2560, 34816)), ())"
        for value in (['runner'], ['runner', 6, {}], ['runner', 6, [], []],
                      ['runner', 6, [], {}, 'unknown']):
            with self.subTest(value=value), \
                 patch.object(Path, 'read_text', return_value=json.dumps({key: value})):
                with self.assertRaisesRegex(ValueError, 'invalid FlashInfer cache entry'):
                    flashinfer_rows(Path('cache.json'))

    def test_target_moe_statistics_preserve_full_signature_and_winner(self):
        key = ("('trtllm::fused_moe::gemm1', 'MoERunner', "
               "((1, 4096), (256, 1024, 2048), (0,), (256, 4096, 256), (0,)), "
               "(torch.bfloat16, torch.uint8, torch.bfloat16, 6, 4, 1, 1, "
               "False, False, True, False, False, False, True, 3, False, False))")
        winner = ['MoERunner', 4]
        signature = ['cuda_graph_profile_replays', None, 'l2_cache_policy', 'hot']
        statistics = dict(time_ms=.02193, runner_up_ms=.021939,
                          margin=.000438, candidates=100)
        results = []
        for value in (winner, winner + [signature], winner + [signature, statistics]):
            with patch.object(Path, 'read_text', return_value=json.dumps({key: value})):
                results.append(flashinfer_moe_rows(Path('cache.json')))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])
        self.assertEqual(results[2][0]['tactic'], 4)
        self.assertEqual(results[2][0]['m_bucket'], 1)

    def setUp(self):
        self.scalar = dict(op='gemm', runner='ScalarRunner', m_bucket=1,
                           n=512, k=128, tactic=37)
        self.other = dict(self.scalar, runner='TupleRunner', tactic=[[128, 32], True])

    def test_shared_cache_preserves_selected_runner_and_input(self):
        cache = [self.other, self.scalar, dict(self.scalar, m_bucket=2, tactic=40)]
        before = copy.deepcopy(cache)
        self.assertEqual(package_flashinfer_rows([self.scalar], cache), cache[1:])
        self.assertEqual(cache, before)

    def test_cannot_substitute_other_backend_for_missing_runner(self):
        with self.assertRaisesRegex(ValueError, 'lacks selected'):
            package_flashinfer_rows([self.scalar], [self.other])

    def test_unsupported_selected_tactic_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'different tactic ABI'):
            package_flashinfer_rows([self.scalar], [dict(self.scalar, tactic=self.other['tactic'])])

    def test_package_runners_of_one_op_keep_one_winner_per_shape(self):
        # Upstream tunes the CuTe DSL MXFP8 GEMM against its warp split-K
        # variant; the package keeps whichever won each shape.
        warp = dict(self.other, m_bucket=2)
        cache = [self.scalar, warp, dict(self.other, runner='ThirdRunner')]
        self.assertEqual(package_flashinfer_rows([self.scalar, self.other], cache),
                         [self.scalar, warp])
        with self.assertRaisesRegex(ValueError, 'contradicts the package runners'):
            package_flashinfer_rows([self.scalar], [self.scalar], {'gemm': 'TupleRunner'})

    def test_ambiguous_cache_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'ambiguous package tactic keys'):
            package_flashinfer_rows([self.scalar, self.other], [self.scalar, self.other])
        with self.assertRaisesRegex(ValueError, 'ambiguous package tactic keys'):
            package_flashinfer_rows([self.scalar], [self.scalar, dict(self.scalar, extras=['bf16'])])

    def test_trtllm_fp4_moe_and_cute_dsl_rows(self):
        moe = ("('flashinfer::trtllm_fp4_block_scale_moe', 'MoERunner', ((8, 4096), (8, 288), "
               "(8, 8), (8, 8), (8, 2048), (8, 256), (0,), (0,)), ('Module', 8, 288, 288, 0, "
               "17826818, 17826818, 0, 4096, 4096, 1024, 3, True, 0, False, False))")
        gemm = ("('fp4_gemm', 'CuteDSLFp4GemmRunner', ((8, 2048), (2048, 12288), (-1, 256), "
                "(256, 12288), (), (0,), (-1, 12288), (0,), (0,), (-1,)), ())")
        mla = ("('trtllm_batch_decode_mla', 'TrtllmGenMlaDecodeRunner', ((8, 1, 32, 512),), ())")
        cache = {'_metadata': {}, moe: ['MoERunner', [32, 20], ['l2_cache_policy', 'cold'],
                                      dict(time_ms=.2, runner_up_ms=None, margin=None, candidates=1)],
                 gemm: ['CuteDSLFp4GemmRunner', [[128, 32], [2, 1], True, False, 'sm100', None]],
                 mla: ['TrtllmGenMlaDecodeRunner', -1]}
        with patch.object(Path, 'read_text', return_value=json.dumps(cache)):
            moe_rows = trtllm_moe_rows(Path('cache.json'))
            gemm_rows = flashinfer_rows(Path('cache.json'))
        self.assertEqual([(r['m_bucket'], r['hidden_size'], r['intermediate_size'], r['num_experts'],
                           r['num_local_experts'], r['top_k'], r['tactic']) for r in moe_rows],
                         [(8, 4096, 1024, 288, 288, 8, [32, 20])])
        # The fallback MLA winner is omitted; the CuTe tuple keeps its runner.
        self.assertEqual([(r['runner'], r['m_bucket'], r['n'], r['k'], r['tactic']) for r in gemm_rows],
                         [('CuteDSLFp4GemmRunner', 8, 12288, 4096,
                           [[128, 32], [2, 1], True, False, 'sm100', None])])
        # CuteDSLMxfp8GemmRunner records its dtype already quoted (DeepSeek V4.1
        # block-32 FP8 linears on SM100): a[M, K], b[K, N].
        mxfp8 = ("('mxfp8_gemm', 'CuteDSLMxfp8GemmRunner', ((16, 1280), (1280, 4096), (-1,), "
                 "(163840,), (0,), (-1, 4096), (41943040,)), ('torch.bfloat16', True))")
        with patch.object(Path, 'read_text', return_value=json.dumps(
                {mxfp8: ['CuteDSLMxfp8GemmRunner', [[128, 64], [4, 1], False, False, 1],
                         ['cuda_graph_profile_replays', 1, 'l2_cache_policy', 'cold']]})):
            mxfp8_rows = flashinfer_rows(Path('cache.json'))
        self.assertEqual([(r['op'], r['runner'], r['m_bucket'], r['n'], r['k'], r['tactic'], r['extras'])
                          for r in mxfp8_rows],
                         [('mxfp8_gemm', 'CuteDSLMxfp8GemmRunner', 16, 4096, 1280,
                           [[128, 64], [4, 1], False, False, 1], ['torch.bfloat16', 'True'])])
        shared = moe.replace("288, 288, 0,", "288, 288, 1,")
        with patch.object(Path, 'read_text', return_value=json.dumps({shared: ['MoERunner', [32, 20]]})):
            with self.assertRaisesRegex(ValueError, 'outside the native method'):
                trtllm_moe_rows(Path('cache.json'))


class DeviceTables(unittest.TestCase):
    """One autotune table per GPU (kernels/BUILD.md, "Per-GPU autotune tables")."""

    RTX5090 = 'NVIDIA GeForce RTX 5090'
    PRO6000 = 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition'

    def setUp(self):
        self.row = dict(op='fp8_gemm', runner='CublasFp8GemmRunner', m_bucket=4,
                        n=256, k=128, tactic=2, extras=[])
        self.kkt = dict(kernel='kkt', key=[48, 'torch.bfloat16'], config=dict(BK=64))
        self.legacy = {'triton_attention': {'block': 64}, 'flashinfer': [self.row],
                       'triton': [dict(self.kkt, key=[48])]}
        self.stamp = dict(flashinfer_version='0.6.18', cuda_version='13.0',
                          cublas_version='13.1.1', gpu=self.PRO6000)

    def add(self, tuning, observed, triton=(), stamp=None, legacy_gpu=None):
        return add_device_table(tuning, stamp or self.stamp, {'flashinfer_cache_sha256': 'abc'},
                                observed, list(triton), '0.6.18', legacy_gpu)

    def test_legacy_table_is_kept_for_the_gpu_it_was_recorded_on(self):
        tuning, table = self.add(self.legacy, [dict(self.row, tactic=6)], legacy_gpu=self.RTX5090)
        self.assertEqual(tuning['triton_attention'], {'block': 64})
        gpus = [t['_metadata']['gpu'] for t in tuning['tables']]
        self.assertEqual(gpus, [self.RTX5090, self.PRO6000])
        self.assertEqual(tuning['tables'][0]['flashinfer'], [self.row])
        self.assertEqual(table['flashinfer'][0]['tactic'], 6)
        self.assertEqual(table['_metadata'], self.stamp)
        self.assertEqual(table['_source'], {'flashinfer_cache_sha256': 'abc'})
        # Triton results the run did not observe carry over as explicit values.
        self.assertEqual(table['triton'], [dict(self.kkt, key=[48])])

    def test_triton_only_table_stays_shared_across_gpus(self):
        triton_only = {'triton_attention': {'block': 64}, 'flashinfer': [],
                       'triton': [dict(self.kkt, key=[48])]}
        # Without a selected runner no FlashInfer tactic is imported.
        _, table = add_device_table(triton_only, self.stamp, {}, [self.row], [], '0.6.18')
        self.assertEqual(table['flashinfer'], [])
        tuning, table = add_device_table(triton_only, self.stamp, {}, [self.row], [], '0.6.18',
                                         runners={'fp8_gemm': 'CublasFp8GemmRunner'})
        # The Triton rows stay at the root, for every GPU of the target.
        self.assertEqual(tuning['triton'], [dict(self.kkt, key=[48])])
        self.assertEqual(tuning['triton_attention'], {'block': 64})
        self.assertNotIn('flashinfer', tuning)
        self.assertEqual([t['_metadata']['gpu'] for t in tuning['tables']], [self.PRO6000])
        self.assertEqual(table['flashinfer'], [self.row])
        self.assertEqual(table['triton'], [])
        # Re-importing keeps them shared; a contradicting observation is refused.
        again, _ = add_device_table(tuning, self.stamp, {}, [self.row],
                                    [dict(self.kkt, key=[48])], '0.6.18')
        self.assertEqual(again, tuning)
        with self.assertRaisesRegex(ValueError, 'contradicts the shared row'):
            add_device_table(tuning, self.stamp, {}, [self.row],
                             [dict(self.kkt, config=dict(BK=32))], '0.6.18')
        with self.assertRaisesRegex(ValueError, 'contradicts the package runner'):
            add_device_table(tuning, self.stamp, {}, [self.row], [], '0.6.18',
                             runners={'fp8_gemm': 'OtherRunner'})

    def test_unstamped_table_needs_its_gpu(self):
        with self.assertRaisesRegex(ValueError, '--legacy-gpu'):
            self.add(self.legacy, [self.row])

    def test_same_gpu_is_replaced_and_observed_triton_wins(self):
        tuning, _ = self.add(self.legacy, [self.row], legacy_gpu=self.RTX5090)
        tuning, table = self.add(tuning, [dict(self.row, tactic=9)],
                                 [dict(self.kkt, config=dict(BK=32))])
        self.assertEqual(len(tuning['tables']), 2)
        self.assertEqual(table['flashinfer'][0]['tactic'], 9)
        self.assertEqual(table['triton'], [dict(self.kkt, key=[48], config=dict(BK=32))])

    def test_cache_from_another_flashinfer_release_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'FlashInfer 0.6.17'):
            self.add(self.legacy, [self.row], stamp=dict(self.stamp, flashinfer_version='0.6.17'),
                     legacy_gpu=self.RTX5090)

    def test_structured_gemm_and_moe_rows_are_device_local(self):
        legacy = dict(self.legacy, flashinfer=[dict(self.row, tactic=[[128, 32], True])],
                      flashinfer_trtllm_moe=[dict(op='flashinfer::trtllm_bf16_moe',
                                                 m_bucket=8, tactic=[32, 20])])
        observed = [dict(legacy['flashinfer'][0], tactic=[[128, 16], False])]
        moe = [dict(legacy['flashinfer_trtllm_moe'][0], tactic=[16, 7])]
        before = copy.deepcopy(legacy)
        tuning, table = add_device_table(legacy, self.stamp, {}, observed, [], '0.6.18',
                                         self.RTX5090, observed_moe=moe)
        self.assertEqual(legacy, before)
        self.assertEqual(table['flashinfer'], observed)
        self.assertEqual(table['flashinfer_trtllm_moe'], moe)
        self.assertEqual(tuning['tables'][0]['flashinfer_trtllm_moe'],
                         legacy['flashinfer_trtllm_moe'])
        with self.assertRaisesRegex(ValueError, 'lacks selected package MoE'):
            add_device_table(legacy, self.stamp, {}, observed, [], '0.6.18', self.RTX5090)
        _, table = add_device_table(legacy, self.stamp, {}, observed, [], '0.6.18', self.RTX5090,
                                    allow_missing_moe=True)
        self.assertEqual(table['flashinfer_trtllm_moe'], [])

    def test_moe_rows_with_one_package_key_are_rejected(self):
        # The routing inputs are part of upstream's cache key but not of the
        # package's, so logits-routed and precomputed-routing winners of one
        # shape and bucket collide; AutotuneTable refuses duplicate rows.
        shape = dict(op='flashinfer::trtllm_fp8_block_scale_moe', m_bucket=8, hidden_size=4096,
                     intermediate_size=2048, num_experts=288, num_local_experts=36, top_k=8,
                     output_width=4096)
        legacy = dict(self.legacy, flashinfer_trtllm_moe=[dict(shape, tactic=[32, 20])])
        moe = [dict(shape, tactic=[16, 8]), dict(shape, tactic=[8, 2])]
        with self.assertRaisesRegex(ValueError, 'ambiguous package MoE tactic keys'):
            add_device_table(legacy, self.stamp, {}, [self.row], [], '0.6.18', self.RTX5090,
                             observed_moe=moe)
        _, table = add_device_table(legacy, self.stamp, {}, [self.row], [], '0.6.18',
                                    self.RTX5090, observed_moe=moe[:1] + [dict(moe[1], m_bucket=16)])
        self.assertEqual(len(table['flashinfer_trtllm_moe']), 2)

    def test_moe_rows_of_one_shape_with_other_formats_are_kept(self):
        # One operation serves NVFP4 and MXFP4 experts; the runner's formats
        # (extras 5 and 6) are part of AutotuneTable's key.
        shape = dict(op='flashinfer::trtllm_fp4_block_scale_moe', m_bucket=8, hidden_size=5120,
                     intermediate_size=2304, num_experts=384, num_local_experts=48, top_k=6,
                     output_width=5120)
        def extras(activation, weights):
            return ['Module', '6', '48', '384', '0', activation, weights, '0', '5120', '5120',
                    '2304', '3', 'True', '0', 'False', 'False']
        mxfp4 = dict(shape, tactic=[128, 25], extras=extras('17827853', '17826828'))
        nvfp4 = dict(shape, tactic=[32, 4], extras=extras('17826818', '17826818'))
        legacy = dict(self.legacy, flashinfer_trtllm_moe=[mxfp4])
        _, table = add_device_table(legacy, self.stamp, {}, [self.row], [], '0.6.18',
                                    self.RTX5090, observed_moe=[mxfp4, nvfp4])
        self.assertEqual(table['flashinfer_trtllm_moe'], [mxfp4, nvfp4])
        with self.assertRaisesRegex(ValueError, 'ambiguous package MoE tactic keys'):
            add_device_table(legacy, self.stamp, {}, [self.row], [], '0.6.18', self.RTX5090,
                             observed_moe=[mxfp4, dict(mxfp4, tactic=[64, 9])])

    def test_add_moe_formats_keeps_the_table_and_adds_only_new_formats(self):
        shape = dict(op='flashinfer::trtllm_fp4_block_scale_moe', m_bucket=8, hidden_size=5120,
                     intermediate_size=2304, num_experts=384, num_local_experts=48, top_k=6,
                     output_width=5120)
        def extras(activation, weights):
            return ['Module', '6', '48', '384', '0', activation, weights, '0', '5120', '5120',
                    '2304', '3', 'True', '0', 'False', 'False']
        mxfp4 = dict(shape, tactic=[128, 25], extras=extras('17827853', '17826828'))
        nvfp4 = dict(shape, tactic=[32, 4], extras=extras('17826818', '17826818'))
        retuned = dict(mxfp4, tactic=[64, 9])
        table = dict(_metadata=self.stamp, _source={'flashinfer_cache_sha256': 'abc'},
                     flashinfer=[self.row], flashinfer_trtllm_moe=[mxfp4], triton=[])
        tuning = {'provenance': {'target': 'sm103'}, 'tables': [table]}
        before = copy.deepcopy(tuning)
        result, added = add_moe_formats(tuning, self.stamp, {'flashinfer_cache_sha256': 'def'},
                                        [retuned, nvfp4, dict(nvfp4, m_bucket=16)], '0.6.18')
        self.assertEqual(tuning, before)
        self.assertEqual(result['provenance'], before['provenance'])
        self.assertEqual(added['flashinfer_trtllm_moe'], [mxfp4, nvfp4, dict(nvfp4, m_bucket=16)])
        self.assertEqual(added['flashinfer'], [self.row])
        self.assertEqual(added['_source'], {
            'flashinfer_cache_sha256': 'abc',
            'added_moe': [{'flashinfer_cache_sha256': 'def',
                           'formats': [['17826818', '17826818']]}]})
        self.assertEqual(result['tables'], [added])
        # A row the table holds is never retuned.
        with self.assertRaisesRegex(ValueError, 'no MoE rows the table has no row for'):
            add_moe_formats(result, self.stamp, {}, [retuned, nvfp4], '0.6.18')
        # A format the table holds gains the buckets it has no row for.
        _, extended = add_moe_formats(result, self.stamp, {'flashinfer_cache_sha256': 'ghi'},
                                      [retuned, nvfp4, dict(nvfp4, m_bucket=32)], '0.6.18')
        self.assertEqual(extended['flashinfer_trtllm_moe'],
                         [mxfp4, nvfp4, dict(nvfp4, m_bucket=16), dict(nvfp4, m_bucket=32)])
        self.assertEqual(extended['_source']['added_moe'][1:], [
            {'flashinfer_cache_sha256': 'ghi', 'formats': [['17826818', '17826818']]}])
        with self.assertRaisesRegex(ValueError, 'another environment'):
            add_moe_formats(tuning, dict(self.stamp, cublas_version='13.2.0'), {}, [nvfp4],
                            '0.6.18')
        # A field no device is admitted by may differ.
        _, other = add_moe_formats(tuning, dict(self.stamp, cutlass_dsl_version='other install'),
                                   {}, [nvfp4], '0.6.18')
        self.assertEqual(other['_metadata'], self.stamp)
        self.assertEqual(other['flashinfer_trtllm_moe'], [mxfp4, nvfp4])
        with self.assertRaisesRegex(ValueError, 'no table for this GPU'):
            add_moe_formats(tuning, dict(self.stamp, gpu=self.RTX5090), {}, [nvfp4], '0.6.18')
        with self.assertRaisesRegex(ValueError, 'ambiguous package MoE tactic keys'):
            add_moe_formats(tuning, self.stamp, {}, [nvfp4, dict(nvfp4, tactic=[8, 1])], '0.6.18')

    def test_metadata_and_cache_identity_survive_normalization(self):
        from normalize_autotune import flashinfer_metadata, flashinfer_source
        import hashlib
        text = json.dumps({'_metadata': dict(self.stamp, cutlass_dsl_version='stack')})
        with patch.object(Path, 'read_text', return_value=text), \
             patch.object(Path, 'read_bytes', return_value=text.encode()):
            self.assertEqual(flashinfer_metadata(Path('cache.json')),
                             dict(self.stamp, cutlass_dsl_version='stack'))
            self.assertEqual(flashinfer_source(Path('cache.json')),
                             {'flashinfer_cache_sha256': hashlib.sha256(text.encode()).hexdigest()})

    def test_clone_cli_preserves_input_and_updates_manifest(self):
        import hashlib
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            package = root / 'package'
            package.mkdir()
            raw = (json.dumps(self.legacy) + '\n').encode()
            (package / 'tuning.json').write_bytes(raw)
            (package / 'manifest.json').write_text(json.dumps({'data_files': [
                dict(name='tuning', file='tuning.json', sha256=hashlib.sha256(raw).hexdigest(),
                     bytes=len(raw))]}))
            tool = Path(__file__).resolve().parents[2] / 'tools/aot/clone_autotune_package.py'
            version = pinned_version((tool.parents[2] / 'docker/requirements-build.lock').read_text(),
                                     'flashinfer-python')
            cache = root / 'cache.json'
            key = "('fp8_gemm', 'CublasFp8GemmRunner', ((1, 4, 128), (1, 128, 256)), ())"
            cache.write_text(json.dumps({'_metadata': dict(self.stamp, flashinfer_version=version),
                                         key: ['CublasFp8GemmRunner', 6]}))
            output = root / 'clone'
            run = subprocess.run([sys.executable, str(tool), '--package', str(package),
                '--output', str(output), '--flashinfer', str(cache), '--legacy-gpu', self.RTX5090],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual((package / 'tuning.json').read_bytes(), raw)
            result = json.loads((output / 'tuning.json').read_text())
            self.assertEqual(len(result['tables']), 2)
            table = next(t for t in result['tables'] if t['_metadata']['gpu'] == self.PRO6000)
            self.assertEqual(table['flashinfer'][0]['tactic'], 6)
            self.assertEqual(table['_source']['flashinfer_cache_sha256'],
                             hashlib.sha256(cache.read_bytes()).hexdigest())
            record = json.loads((output / 'manifest.json').read_text())['data_files'][0]
            self.assertEqual(record['sha256'], hashlib.sha256((output / 'tuning.json').read_bytes()).hexdigest())
            self.assertEqual(record['bytes'], (output / 'tuning.json').stat().st_size)

    def test_clone_carries_the_kernels_shared_with_other_packages(self):
        import hashlib
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            # <target>/_shared/<sha256>/<file> (tools/aot/package_layout.py).
            package = root / 'sm90' / 'package'
            package.mkdir(parents=True)
            kernel = b'shared kernel'
            sha256 = hashlib.sha256(kernel).hexdigest()
            stored = root / 'sm90' / '_shared' / sha256 / 'k.so'
            stored.parent.mkdir(parents=True)
            stored.write_bytes(kernel)
            raw = (json.dumps(self.legacy) + '\n').encode()
            (package / 'tuning.json').write_bytes(raw)
            manifest = {'kernels': [dict(file='k.so', sha256=sha256, bytes=len(kernel), shared=True)],
                        'data_files': [dict(name='tuning', file='tuning.json',
                                            sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))]}
            (package / 'manifest.json').write_text(json.dumps(manifest))
            tool = Path(__file__).resolve().parents[2] / 'tools/aot/clone_autotune_package.py'
            output = root / 'elsewhere' / 'clone'
            output.parent.mkdir()
            run = subprocess.run([sys.executable, str(tool), '--package', str(package),
                '--output', str(output), '--legacy-gpu', self.RTX5090],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            record = json.loads((output / 'manifest.json').read_text())['kernels'][0]
            self.assertNotIn('shared', record)
            self.assertEqual((output / 'k.so').read_bytes(), kernel)
            self.assertEqual(record['sha256'], sha256)
            # The input package and the target store are unchanged.
            self.assertEqual(json.loads((package / 'manifest.json').read_text()), manifest)
            self.assertFalse((package / 'k.so').exists())

    def test_merged_tp_caches_keep_every_winner_and_reject_conflicts(self):
        import tempfile
        from merge_flashinfer_caches import merge_caches
        tp1 = "('fp4_gemm', 'CutlassFp4GemmRunner', ((8, 2560), (2560, 34816)), ())"
        tp2 = "('fp4_gemm', 'CutlassFp4GemmRunner', ((8, 2560), (2560, 17408)), ())"
        stamp = dict(self.stamp, gpu=self.RTX5090)
        rank0 = {'_metadata': stamp, '_generation': 'a', tp2: ['CutlassFp4GemmRunner', 3, [1], {}]}
        rank1 = {'_metadata': stamp, '_generation': 'b', tp2: ['CutlassFp4GemmRunner', 3, [2], {}]}
        target = {'_metadata': stamp, tp1: ['CutlassFp4GemmRunner', 5]}
        merged = merge_caches([('tp1', target), ('tp2-rank0', rank0), ('tp2-rank1', rank1)])
        self.assertEqual(merged['_metadata'], stamp)
        self.assertNotIn('_generation', merged)
        self.assertEqual(merged[tp1], ['CutlassFp4GemmRunner', 5])
        self.assertEqual(merged[tp2], rank0[tp2])
        with tempfile.TemporaryDirectory() as scratch:
            cache = Path(scratch) / 'merged.json'
            cache.write_text(json.dumps(merged))
            rows = {(r['n'], r['tactic']) for r in flashinfer_rows(cache)}
        self.assertEqual(rows, {(34816, 5), (17408, 3)})
        with self.assertRaisesRegex(ValueError, 'conflicting FlashInfer winners .* tp2-rank1'):
            merge_caches([('tp2-rank0', rank0),
                          ('tp2-rank1', dict(rank1, **{tp2: ['CutlassFp4GemmRunner', 4]}))])
        with self.assertRaisesRegex(ValueError, 'differs in gpu'):
            merge_caches([('a', target), ('b', dict(target, _metadata=self.stamp))])
        with self.assertRaisesRegex(ValueError, 'no FlashInfer _metadata'):
            merge_caches([('a', {tp1: ['CutlassFp4GemmRunner', 5]})])

    def test_first_wins_merge_keeps_the_first_runs_winner_per_shape(self):
        from merge_flashinfer_caches import keep_first_winners, merge_caches
        shape = "((8, 2560), (2560, 17408)), ())"
        cutlass = f"('fp4_gemm', 'CutlassFp4GemmRunner', {shape}"
        cudnn = f"('fp4_gemm', 'CudnnFp4GemmRunner', {shape}"
        other = "('fp4_gemm', 'CutlassFp4GemmRunner', ((8, 2560), (2560, 34816)), ())"
        stamp = dict(self.stamp, gpu=self.RTX5090)
        first = {'_metadata': stamp, cutlass: ['CutlassFp4GemmRunner', 3]}
        # A later run re-tunes the shape twice (another tactic, another runner)
        # and adds a shape of its own.
        later = {'_metadata': stamp, cudnn: ['CudnnFp4GemmRunner', 1], other: ['CutlassFp4GemmRunner', 5]}
        again = {'_metadata': stamp, cutlass: ['CutlassFp4GemmRunner', 4]}
        caches, dropped = keep_first_winners([('first', first), ('later', later), ('again', again)])
        merged = merge_caches(caches)
        self.assertEqual({k: v for k, v in merged.items() if k != '_metadata'},
                         {cutlass: ['CutlassFp4GemmRunner', 3], other: ['CutlassFp4GemmRunner', 5]})
        self.assertEqual([(d['dropped'], d['dropped_from'], d['kept_from']) for d in dropped],
                         [(['CudnnFp4GemmRunner', 1], 'later', 'first'),
                          (['CutlassFp4GemmRunner', 4], 'again', 'first')])
        self.assertIn(cudnn, later, 'the inputs are not modified')
        # A repeat of the same winner is not a conflict.
        self.assertEqual(keep_first_winners([('a', first), ('b', dict(first))])[1], [])

    def test_triton_boolean_key_dimensions_are_integers(self):
        # SGLang's KDA kernels key on boolean constexprs (USE_GATE_LOWER_BOUND,
        # fused paths); the native table stops at the first non-number, so a
        # true/false key would lose those dimensions and never be looked up.
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kda_gate_chunk_cumsum_vector_kernel.autotune.json'
            best = {'kwargs': {'BS': 64}, 'num_warps': 8, 'num_ctas': 1, 'num_stages': 3}
            slow = {'kwargs': {'BS': 32}, 'num_warps': 2, 'num_ctas': 1, 'num_stages': 3}
            path.write_text(json.dumps({
                'key': [16, 128, 64, True, False, 'torch.bfloat16', 'torch.float32'],
                'configs_timings': [[slow, [2.0, 1.9, 2.1]], [best, [1.0, 0.9, 1.1]]]}))
            row, = triton_rows([path])
        self.assertEqual(row['key'][:5], [16, 128, 64, 1, 0])
        self.assertIs(type(row['key'][3]), int)
        self.assertEqual(row['config'], {'BS': 64, 'num_warps': 8, 'num_stages': 3, 'num_ctas': 1})
        self.assertEqual(add_device_table(
            {'tables': []}, {'gpu': 'G', 'flashinfer_version': '1'}, {}, [], [row], '1')[1]['triton'][0]['key'],
            [16, 128, 64, 1, 0])

    def test_pinned_version_reads_the_lock(self):
        lock = 'einops==0.8.2 \\\n    --hash=sha256:00\nflashinfer-python==0.6.18 \\\n'
        self.assertEqual(pinned_version(lock, 'flashinfer-python'), '0.6.18')
        with self.assertRaisesRegex(ValueError, 'not pinned'):
            pinned_version(lock, 'triton')


if __name__ == '__main__':
    unittest.main()
