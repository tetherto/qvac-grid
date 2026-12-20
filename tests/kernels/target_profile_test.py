#!/usr/bin/env python3
"""Target recipes stay isolated and never reattribute P's capture evidence."""
import importlib.util
import hashlib
import ast
import collections
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools/aot'))
import target_profile
import assemble_package
import native_abi_census
import target_tiny_gemm
from unittest.mock import patch


class TargetProfileTest(unittest.TestCase):
    def test_hicache_aot_wrappers_match_target(self):
        source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
        if not source:
            self.skipTest('upstream source missing')
        path = Path(source)/'python/sglang/kernels/ops/kvcache/hicache.py'
        tree = ast.parse(path.read_text())
        names = {'_default_unroll', '_jit_hicache_module', '_jit_hicache_staged_module',
                 '_jit_hicache_tma_module', '_jit_hicache_page_unified_module',
                 '_jit_page_unified_write_back'}
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        for fn in funcs:
            fn.decorator_list = []
        ns = dict(load_jit=lambda name, *args, **kw: kw,
                  make_cpp_args=lambda *args: ', '.join(
                      str(v).lower() if isinstance(v, bool) else str(v) for v in args))
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id.startswith('TMA_') for t in n.targets):
                exec(compile(ast.Module(body=[n], type_ignores=[]), str(path), 'exec'), ns)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *funcs], type_ignores=[])), str(path), 'exec'), ns)
        modules = json.loads((REPO/'kernels/specs/tvm_ffi_modules.json').read_text())['modules']
        records = [m for m in modules if 'hicache_transfer' in m.get('selectors', {})]
        self.assertTrue(records)
        for record in records:
            family = record['selectors']['hicache_transfer']
            if family == 'compressed_token':
                self.check_compressed_token(Path(source), record)
                continue
            if family == 'tma':
                expected = ns['_jit_hicache_tma_module'](block_quota=ns['TMA_BLOCK_QUOTA'])
            else:
                size = int(record['selectors']['element_bytes'])
                if family == 'page_unified_register':
                    expected = ns['_jit_hicache_page_unified_module'](element_size=size, block_quota=2)
                elif family == 'page_unified_write_back':
                    expected = ns['_jit_page_unified_write_back'](size)
                elif family == 'page_unified_mla_write_back':
                    expected = ns['_jit_page_unified_write_back'](size, is_mla=True)
                else:
                    fn = '_jit_hicache_module' if family == 'register' else '_jit_hicache_staged_module'
                    expected = ns[fn](element_size=size, unroll=ns['_default_unroll'](size), block_quota=2)
            self.assertEqual(record['cuda_files'], expected['cuda_files'])
            for wrapper in record['wrappers']:
                self.assertIn(tuple(wrapper), expected['cuda_wrappers'])

    def check_compressed_token(self, source, record):
        # hisparse.py:_jit_dsv4_transfer_module(block_size=1024); its
        # row addressing constants come from
        # sgl_kernel/deepseek_v4/kvcacheio.cuh.
        path = source/'python/sglang/kernels/ops/kvcache/hisparse.py'
        tree = ast.parse(path.read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == '_jit_dsv4_transfer_module')
        fn.decorator_list = []
        ns = dict(load_jit=lambda name, *args, **kw: kw,
                  make_cpp_args=lambda *args: ', '.join(str(v) for v in args))
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, fn], type_ignores=[])), str(path), 'exec'), ns)
        default = next(a for a in next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                       and n.name == 'transfer_cache_dsv4_mla').args.defaults)
        expected = ns['_jit_dsv4_transfer_module'](ast.literal_eval(default))
        self.assertEqual(record['cuda_files'], expected['cuda_files'])
        self.assertEqual([w[1] for w in record['wrappers']], [w[1] for w in expected['cuda_wrappers']])
        header = (source/'python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kvcacheio.cuh').read_text()
        constant = lambda name: int(next(line.split('=')[1].strip(' ;')
                                         for line in header.splitlines() if f' {name} =' in line))
        slots = constant('kPageSize')
        item = constant('kValueBytes') + constant('kScaleBytes')
        self.assertEqual(record['selectors']['page_slots'], str(slots))
        self.assertEqual(record['selectors']['page_bytes'], str(-(-item * slots // 576) * 576))

    def test_hicache_packages_export_c10_transfers(self):
        # Production templates carry the HiCache C10 dependency; no package
        # relies on another model preloading common_ops.
        modules = json.loads((REPO/'kernels/specs/tvm_ffi_modules.json').read_text())['modules']
        packages = {p for m in modules if 'hicache_transfer' in m.get('selectors', {}) for p in m['packages']}
        self.assertIn('qwen3_5', packages)
        libraries = json.loads((REPO/'kernels/specs/c10_libraries.json').read_text())['libraries']
        common = next(x for x in libraries if x['id'] == 'sgl_kernel_common_ops')
        direct = ['sgl_kernel::transfer_kv_direct', 'sgl_kernel::transfer_kv_per_layer_direct_pf_lf',
                  'sgl_kernel::transfer_kv_all_layer_direct_lf_pf', 'sgl_kernel::transfer_kv_per_layer_mla',
                  'sgl_kernel::transfer_kv_per_layer_mla_pf_lf', 'sgl_kernel::transfer_kv_all_layer_mla',
                  'sgl_kernel::transfer_kv_all_layer_mla_lf_pf']
        self.assertTrue(set(direct) <= set(common['entrypoints']))
        for package in sorted(packages):
            self.assertIn(package, common['packages'])
            manifest = json.loads((REPO/'kernels/packages/sm90'/package/'manifest.json').read_text())
            records = [r for r in manifest['kernels'] if r.get('abi_kind') == 'c10_dispatcher'
                       and r['file'].startswith('libsgl_kernel_common_ops_')]
            self.assertEqual(len(records), 1, package)
            record = records[0]
            self.assertEqual(record['symbol'], record['entrypoints'][0])
            self.assertTrue(set(direct) <= set(record['entrypoints']), package)

    def test_promoted_registry_and_package_closure(self):
        pin = assemble_package.PINNED_COMMIT
        registry = json.loads((REPO/'registry/models.json').read_text())
        self.assertEqual(registry['upstream_commit'], pin)
        ids = {entry.get('aot_manifest_id') for entry in registry['entries']}
        ids.update(x for entry in registry['entries'] for x in entry.get('aot_manifest_ids', []))
        packages = REPO/'kernels/packages'
        sm103 = sorted(packages.glob('sm103/*/manifest.json'))
        self.assertTrue(sm103)
        for path in [*packages.glob('sm90/*/manifest.json'), *sm103,
                     packages/'sm121/qwen3_5/manifest.json']:
            manifest = json.loads(path.read_text())
            self.assertEqual(manifest['upstream_sglang_commit'], pin)
            self.assertEqual(manifest['qualification_revision'], pin)
            self.assertFalse(manifest['preparation_only'])
            self.assertNotIn('pending_abi_migration', manifest)
            self.assertIn(manifest['manifest_id'], ids)
        for path in sm103:
            # Re-recorded on a B300 at the pin, not carried over from an older revision.
            manifest = json.loads(path.read_text())
            table, = json.loads((path.parent/'tuning.json').read_text())['tables']
            self.assertTrue(table['_metadata']['gpu'].startswith('NVIDIA B300'))
            self.assertEqual(manifest['reference_data_revisions']['tuning.json']['flashinfer'], pin)
        package = packages/'sm121/qwen3_5'
        manifest = json.loads((package/'manifest.json').read_text())
        rope = next(r for r in manifest['kernels']
                    if r['semantic_operation'] == 'fused_rope_true_128_bf16')
        self.assertEqual(rope['file'], 'libqvac_grid_jit_fused_rope_true_128_bf16_sm121a.so')
        self.assertLessEqual({'operation': 'table_rope_inplace', 'rotary_dim': '128',
                              'is_neox': 'true', 'tp_independent': 'true'}.items(),
                             rope['selectors'].items())
        self.assertGreater(rope['bytes'], 0)
        table, = json.loads((package/'tuning.json').read_text())['tables']
        self.assertEqual(table['_metadata']['gpu'], 'NVIDIA GB10')
        self.assertEqual(manifest['reference_data_revisions']['tuning.json'],
                         {'flashinfer': pin, 'triton': pin})
        profiles = json.loads((REPO/'tools/refactor_gate/profiles.json').read_text())
        self.assertTrue(profiles)
        self.assertTrue(all(p['oracle_revision'] == pin for p in profiles.values()))

    def test_kda_fused_coverage_matches_target(self):
        source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
        if not source:
            self.skipTest('upstream source missing')
        tree = ast.parse((Path(source)/'python/sglang/kernels/ops/attention/kda_fused_decode.py').read_text())
        heads = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'SUPPORTED_HEADS' for t in n.targets))
        profile = json.loads((REPO/'kernels/specs/targets/production.json').read_text())
        records = [m for m in profile['additional_tvm_modules']
                   if m.get('selectors', {}).get('operation_family') == 'kda_fused_decode']
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(set(json.loads(record['selectors']['heads'])), heads)
            self.assertEqual(record['selectors']['head_dim'], '128')
            self.assertEqual(record['selectors']['conv_width'], '4')
            self.assertIn('--use_fast_math', record['extra_cuda_cflags'])
            self.assertTrue(record['tp_independent'])

    def test_target_registry_keeps_support_and_refreshes_source_identity(self):
        source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
        if not source:
            self.skipTest('upstream source missing')
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'registry.json'
            profile = REPO/'kernels/specs/targets/production.json'
            target_profile.registry(profile, Path(source), output)
            actual = json.loads(output.read_text())
            production = json.loads((REPO/'registry/models.json').read_text())
            self.assertEqual(actual['upstream_commit'], json.loads(profile.read_text())['upstream_revision'])
            self.assertTrue(actual['preparation_only'])
            for before, after in zip(production['entries'], actual['entries']):
                self.assertEqual({k: v for k, v in before.items() if k != 'source_sha256'},
                                 {k: v for k, v in after.items() if k != 'source_sha256'})
            self.assertEqual(len(production['entries']), len(actual['entries']))

    def test_tiny_schedule_closure_against_target(self):
        source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
        if not source:
            self.skipTest('upstream source missing')
        path = Path(source)/'python/sglang/kernels/ops/gemm/tiny_gemm.py'
        tree = ast.parse(path.read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_mma_schedule')
        fn.decorator_list = []
        from types import SimpleNamespace as NS
        profile = json.loads((REPO/'kernels/specs/targets/production.json').read_text())
        modules = [m for m in target_tiny_gemm.modules(profile['tiny_gemm_shapes'])
                   if m.get('selectors', {}).get('operation_family') == 'tiny_gemm']
        for shape, module in zip(profile['tiny_gemm_shapes'], modules):
            if not json.loads(module['selectors']['mma_schedules']):
                continue
            schedules = {tuple(x) for x in json.loads(module['selectors']['mma_schedules'])}
            for sms in (1, 14, 64, 132, 148, 256):
                # Occupancy can suppress any cluster. These probes include
                # narrow GPCs and occupancy-dependent rejection.
                for cap in (1, 4, 16, 32, 128):
                    namespace = dict(_MMA_TILE_N=16, _MMA_CHUNK_K=64,
                        MMASchedule=collections.namedtuple('MMASchedule', 'num_warps cluster_size max_m_tiles'),
                        torch=NS(bfloat16=NS(itemsize=2)), current_arch=lambda: NS(num_sms=sms),
                        get_max_active_clusters=lambda cluster, occupancy: cap * occupancy // cluster)
                    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), namespace)
                    selected = namespace['_mma_schedule'](shape['n'], shape['k'])
                    self.assertIn(tuple(selected), schedules)

    def test_cuda_signature_census_retains_template_and_parameter_abi(self):
        source = 'template <int N, typename T>\nCUTLASS_GLOBAL __launch_bounds__(128) void f(T* x, int n) { body(); }'
        self.assertEqual(native_abi_census.cuda_signatures(source),
                         {'f': 'template <int N, typename T> CUTLASS_GLOBAL void f(T* x, int n)'})
        self.assertEqual(native_abi_census.cuda_signatures(source.replace(
            '__launch_bounds__(128) void', 'void __launch_bounds__(128)')),
            native_abi_census.cuda_signatures(source))

    def test_signature_census_includes_removed_and_changed_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'python/sglang/kernels/ops/example.py'
            source.parent.mkdir(parents=True)
            source.write_text('def f(x, y=1, *, z=None): pass\n')
            spec = dict(modules=[dict(module='sglang.kernels.ops.example', kernels=['f', 'removed'])])
            signatures = native_abi_census.python_signatures(root, spec)
            self.assertEqual(signatures['sglang.kernels.ops.example.f'], 'x, y=1, *, z=None')
            self.assertIsNone(signatures['sglang.kernels.ops.example.removed'])

    def test_target_pins_and_split_leave_production_bytes_unchanged(self):
        base = REPO / 'kernels/specs'
        before = {p: p.read_bytes() for p in base.glob('*.json')}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            profile = base / 'targets/production.json'
            receipt = target_profile.materialize(profile, out)
            python_modules = {entry['module']: entry['kernels'] for entry in
                              json.loads((out/'python_kernel_modules.json').read_text())['modules']}
            self.assertIn('memcpy_triton_kernel',
                          python_modules['sglang.kernels.ops.memory.memcpy_triton'])
            self.assertIn('_write_host_ints_kernel',
                          python_modules['sglang.kernels.ops.memory.small_copy'])
            self.assertEqual(json.loads((out/'flashinfer_jit_modules.json').read_text())['flashinfer_version'], '0.7.4')
            sampling = next(e for e in json.loads((out/'flashinfer_jit_modules.json').read_text())['modules']
                            if e['id'] == 'sampling')
            self.assertEqual(sampling['selectors']['rng_offset'], 'pre_increment')
            mxfp4 = next(e for e in json.loads((out/'flashinfer_jit_modules.json').read_text())['modules']
                         if e['id'] == 'fused_moe_mxfp4')
            self.assertEqual(mxfp4['selectors']['run_moe_abi'], 'nvfp4_4over6_v1')
            with patch.object(target_profile, 'REPO', REPO):
                target_profile.packages(profile, out, 'sm90', out/'templates')
            ds = json.loads((out/'templates/deepseek_v4_tp4/manifest.json').read_text())
            for name in ('deepseek_v4_tp4', 'deepseek_v41_tp8'):
                target = json.loads((out/'templates'/name/'manifest.json').read_text())
                production = json.loads((REPO/'kernels/packages/sm90'/name/'manifest.json').read_text())
                operation = 'sgl_kernel_jit_moe_topk_sum_256_256_true'
                record = next(e for e in target['kernels'] if e['semantic_operation'] == operation)
                self.assertEqual(record['selectors']['topk_sum_abi'], 'scale_v1')
                record = next(e for e in production['kernels'] if e['semantic_operation'] == operation)
                self.assertEqual(record['selectors']['topk_sum_abi'], 'scale_v1')
            for name in ('qwen4_exp', 'glm5_next'):
                target = json.loads((out/'templates'/name/'manifest.json').read_text())
                self.assertFalse(any('moe_topk_sum' in e['semantic_operation'] for e in target['kernels']))
            runner = next(e for e in ds['flashinfer_modules'] if e['operation'] == 'fused_moe_mxfp4')
            self.assertEqual(runner['selectors']['run_moe_abi'], 'nvfp4_4over6_v1')
            import flashinfer_runtime
            self.assertEqual(runner['recipe_sha256'], flashinfer_runtime.recipe(
                json.loads((out/'flashinfer_jit_modules.json').read_text()), 'fused_moe_mxfp4', 'sm90')[1])
            manifest = json.loads((out/'templates/qwen3_5/manifest.json').read_text())
            abi = next(d for d in manifest['data_files'] if d['name'] == 'triton_call_abis')
            content = (out/'templates/qwen3_5'/abi['file']).read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(), abi['sha256'])
            self.assertEqual(json.loads(content)['fused_qkv_split_gdn_prefill_kernel'], 'gating_v1')
            self.assertEqual(json.loads(content)['chunk_fwd_kernel_o'], 'output_indices_v1')
            self.assertEqual(json.loads(content)['fused_sigmoid_gating_delta_rule_update_kernel'], 'tuple_ring_v1')
            self.assertEqual(json.loads(content)['set_mla_kv_buffer_kernel_norope'], 'reserved_skip_index_v1')
            self.assertEqual(json.loads(content)['dsa_kpool_metadata'], 'bounded_scan_v1')
            modules = json.loads((out/'python_kernel_modules.json').read_text())['modules']
            for mode, kernel in [('decode', 'decode'), ('verify', 'target_verify'), ('draft_extend', 'draft_extend')]:
                entry = next(e for e in modules if e['module'] ==
                             'sglang.kernels.ops.attention.dsa.kpool_metadata.' + mode)
                self.assertIn('_fused_dsa_' + kernel + '_metadata_kpool_kernel', entry['kernels'])
            sampling = next(e for e in manifest['flashinfer_modules'] if e['operation'] == 'sampling')
            self.assertEqual(sampling['selectors']['rng_offset'], 'pre_increment')
            self.assertEqual(json.loads((out/'compiler_releases.json').read_text())['sgl_deep_gemm_version'], '0.2.8')
            upstream = json.loads(profile.read_text())['upstream_revision']
            for path, content in before.items():
                d = json.loads((out/path.name).read_text())
                if json.loads(content).get('reference_revision') == upstream:
                    # References recorded again at the profile revision: copied as they are.
                    self.assertEqual((out/path.name).read_bytes(), content)
                    self.assertNotIn('preparation_only', d)
                    continue
                self.assertEqual(d['reference_revision'], json.loads(profile.read_text())['reference_revision'])
                self.assertTrue(d['preparation_only'])
            libraries = json.loads((out/'c10_libraries.json').read_text())['libraries']
            fa3 = next(x for x in libraries if x['id'] == 'sgl_fa3')
            self.assertEqual(fa3['entrypoints'], ['sgl_fa3::fwd', 'sgl_fa3::get_scheduler_metadata'])
            with patch.object(assemble_package, 'SPECS', out):
                records = assemble_package.collect('qwen3_5', 'sm90', 'sm90a')
            self.assertIn('sgl_fa3_fwd', [r['semantic_operation'] for _, r in records])
            self.assertNotIn('sgl_kernel_fwd', [r['semantic_operation'] for _, r in records])
            argmax = [r for _, r in records if r['selectors'].get('operation') == 'sampling_argmax']
            self.assertEqual({r['selectors']['dtype'] for r in argmax}, {'Float', 'Half', 'BFloat16'})
            self.assertTrue(all(r['selectors']['alignment_bytes'] == '16' for r in argmax))
            self.assertTrue(all(r['selectors']['tp_independent'] == 'true' for r in argmax))
            generated = json.loads((out/'tvm_ffi_modules.json').read_text())['modules']
            draft_route = next(m for m in generated if m['id'] == 'route_warp_128_3_sqrtsoftplus')
            self.assertIn('deepseek_v41_tp8', draft_route['packages'])
            self.assertIn('fp32_t_fp32_t_token_bias', [w[0] for w in draft_route['wrappers']])
            draft_package = json.loads((out/'templates/deepseek_v41_tp8/manifest.json').read_text())
            self.assertTrue(any(k['semantic_operation'] == draft_route['id']
                                for k in draft_package['kernels']))
            tiny = [m for m in generated if m.get('selectors', {}).get('operation_family') == 'tiny_gemm']
            self.assertEqual(len(tiny), len(json.loads(profile.read_text())['tiny_gemm_shapes']))
            tuned = next(m for m in tiny if m['selectors']['n'] == '128' and m['selectors']['k'] == '512')
            self.assertEqual(json.loads(tuned['selectors']['simt_schedules']), [[4, 4, 1]])
            self.assertEqual(json.loads(tuned['selectors']['mma_schedules']), [])
            finalize = [m for m in generated if m.get('selectors', {}).get('operation_family') == 'moe_finalize']
            self.assertEqual({int(m['selectors']['top_k']) for m in finalize}, set(range(1, 33)))
            self.assertTrue(all(len(m['wrappers']) == 24 and m['tp_independent'] for m in finalize))
            self.assertTrue(all(m['cuda_files'] == ['moe/moe_finalize_fuse_shared.cuh'] for m in finalize))
            modified = {p.name: p.stat().st_mtime_ns for p in out.glob('*.json')}
            self.assertEqual(receipt, target_profile.materialize(profile, out))
            self.assertEqual(modified, {p.name: p.stat().st_mtime_ns for p in out.glob('*.json')})
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    @staticmethod
    def older_template_repo(root, profile, stale=3, lacking=('hicache_tma', 'transfer_mamba')):
        """A repository root whose sm103/glm5_next template predates the pin.

        The committed template records the build's revision, which preparation
        copies unchanged. This one carries the profile's reference revision,
        `stale` records of deferred modules and none of the `lacking`
        operations, as a template from that revision would.
        """
        (root/'kernels').mkdir(parents=True)
        (root/'kernels/specs').symlink_to(REPO/'kernels/specs')
        template = root/'kernels/packages/sm103/glm5_next'
        shutil.copytree(REPO/'kernels/packages/sm103/glm5_next', template)
        data = json.loads((template/'manifest.json').read_text())
        settings = json.loads(profile.read_text())
        deferred = sorted(settings['deferred_tvm_modules'])
        for key in ('qualification_revision', 'reference_data_revisions', 'preparation_only',
                    'pending_abi_migration', 'reference_revision'):
            data.pop(key, None)
        data['upstream_sglang_commit'] = settings['reference_revision']
        kernels = [r for r in data['kernels'] if r['semantic_operation'] not in lacking
                   and r['file'].removeprefix('libqvac_grid_jit_').rsplit('_', 1)[0] not in deferred]
        kernels += [dict(kernels[0], file=f'libqvac_grid_jit_{module}_sm103a.so',
                         semantic_operation=module) for module in deferred[:stale]]
        data['kernels'] = kernels
        (template/'manifest.json').write_text(json.dumps(data, indent=2) + '\n')
        return root

    def test_sm103_preparation_drops_only_deferred_module_records(self):
        profile = REPO / 'kernels/specs/targets/production.json'
        deferred = json.loads(profile.read_text())['deferred_tvm_modules']
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            repo = self.older_template_repo(out/'repo', profile)
            template = {r['file'] for r in json.loads(
                (repo/'kernels/packages/sm103/glm5_next/manifest.json').read_text())['kernels']}
            stale = {f for f in template if f.removeprefix('libqvac_grid_jit_').rsplit('_', 1)[0] in deferred}
            self.assertEqual(len(stale), 3)
            target_profile.materialize(profile, out)
            with patch.object(target_profile, 'REPO', repo):
                target_profile.packages(profile, out, 'sm103', out/'templates')
            prepared = {r['file'] for r in json.loads(
                (out/'templates/glm5_next/manifest.json').read_text())['kernels']}
            self.assertEqual(prepared & template, template - stale)

    def test_preparation_adds_spec_modules_the_template_lacks(self):
        # Modules added to the specs after a template's revision get build
        # records with the spec's selectors, so selector lookups find them.
        profile = REPO / 'kernels/specs/targets/production.json'
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            repo = self.older_template_repo(out/'repo', profile)
            target_profile.materialize(profile, out)
            for target, package, operation, selectors in (
                    ('sm103', 'glm5_next', 'hicache_tma', {'hicache_transfer': 'tma'}),
                    ('sm103', 'glm5_next', 'transfer_mamba', {})):
                committed = json.loads(
                    (repo/'kernels/packages'/target/package/'manifest.json').read_text())
                self.assertNotIn(operation, {r['semantic_operation'] for r in committed['kernels']})
                with patch.object(target_profile, 'REPO', repo):
                    target_profile.packages(profile, out, target, out/'templates'/target)
                prepared = json.loads(
                    (out/'templates'/target/package/'manifest.json').read_text())
                record = next(r for r in prepared['kernels'] if r['semantic_operation'] == operation)
                self.assertEqual(record['file'], f'libqvac_grid_jit_{operation}_{target}a.so')
                self.assertEqual((record['sha256'], record['bytes']), ('0' * 64, 0))
                self.assertLessEqual(selectors.items(), record['selectors'].items())
                self.assertEqual(record['selectors']['tp_independent'], 'true')

    def test_rejects_production_destination(self):
        base = REPO/'kernels/specs'
        with self.assertRaisesRegex(ValueError, 'separate'):
            target_profile.materialize(base/'targets/production.json', base)


if __name__ == '__main__':
    unittest.main()
