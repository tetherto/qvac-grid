#!/usr/bin/env python3
"""CPU regressions must fail closed; noisy prompts must not mask stable ones."""
import copy
import hashlib
import extend_parity
import traffic_stats
import combine_repetitions
import repeat_cell
import contextlib
import ast
import argparse
import importlib.util
import io
import json
import os
import probe
import image_probe
import parallel
import recheck
import sqlite3
import os
import shutil
import subprocess
import trace as kernel_trace
import sys
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch, Mock
from gate import performance_from_raw, upstream_performance, parity_distributions, upstream_verdict, tail_spreads, load_module, Gate, cpu_regressions, parity, distance, claim, traffic_extra_args, measured_ratio, traffic_cases, performance_verdict, wait_for_load

class GateTests(unittest.TestCase):
    def test_inductor_reference_uses_selected_nested_source_and_rejects_ambiguity(self):
        import gate
        reference = load_module('inductor_source_test', gate.HERE.parent/'aot/inductor_reference.py')
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'oracle.py'
            source.write_text('raise RuntimeError("do not import the whole module")\n'
                'def outer():\n    @unavailable_decorator\n    def compute(x):\n        return x + 7\n')
            self.assertEqual(reference.source_function(source, 'compute', {})(2), 9)
            source.write_text(source.read_text()+'def compute(x):\n    return x\n')
            with self.assertRaisesRegex(ValueError, 'expected one upstream function'):
                reference.source_function(source, 'compute', {})

    def test_target_profiles_resolve_deployed_checkpoints_without_changing_pin(self):
        import gate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hosts = root/'hosts.json'
            hosts.write_text(json.dumps({'custom': dict(models={name: str(root/name) for name in
                ('qwen3_5', 'qwen4_exp', 'glm5_next', 'deepseek_v4', 'deepseek_v41')})}))
            args = SimpleNamespace(hosts=hosts, profiles=gate.HERE/'profiles.json', exact_profiles=True,
                host_profile='custom', out=root/'out', root=root, cpus='0-7')
            g = Gate(args)
            self.assertEqual(g.report['upstream_revision'], gate.PIN)
            for profile in g.profiles.values():
                self.assertEqual(profile['model'], str(root/profile['checkpoint']))
                self.assertIn('--disable-model-defaults', profile['native'])
            self.assertIn('--mamba-radix-cache-strategy', g.profiles['glm5_next']['common'])

    def test_process_memory_uses_physical_uuid_and_keeps_rank_identity(self):
        import gate
        benchmark = load_module('memory_sampler_test', gate.HERE.parent/'benchmark/benchmark_gate.py')
        sampler = benchmark.MemorySampler([3, 5], compute_processes=True)
        with patch.object(benchmark.subprocess, 'check_output', side_effect=[
                '3, GPU-three\n5, GPU-five\n',
                '100, GPU-five, 900\n101, GPU-three, 1200\n102, GPU-other, 5000\n']):
            self.assertEqual(sampler._process_memory(), {'3': 1200, '5': 900})
        self.assertEqual(sampler.gpu_identity, {'3': 'GPU-three', '5': 'GPU-five'})

    def test_incomplete_health_handshake_is_retried(self):
        import gate, http.client
        traffic = load_module('health_handshake_test', gate.HERE.parent/'upstream_reference/traffic_parity.py')
        with patch.object(traffic.urllib.request, 'urlopen', side_effect=http.client.BadStatusLine('')):
            self.assertFalse(traffic.healthy('http://localhost:1234'))

    def test_deployment_locations_are_configurable(self):
        import gate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hosts = root/'hosts.json'
            hosts.write_text(json.dumps({'custom': dict(models={'glm5_next': str(root/'checkpoint')},
                claims=str(root/'claims'), priority_dir=str(root/'priority'))}))
            args = SimpleNamespace(hosts=hosts, profiles=gate.HERE/'profiles.json',
                host_profile='custom', out=root/'out', root=root, cpus='0-7')
            g = Gate(args)
            self.assertEqual(g.profiles['glm5_next']['model'], str(root/'checkpoint'))
            args.claims = args.priority_dir = args.build_cpus = None
            args.gpus, args.any_gpus = [0], 0
            gate.host_resources(args, json.loads(hosts.read_text())['custom'])
            self.assertEqual(args.claims, root/'claims')
            self.assertEqual(args.priority_dir, root/'priority')

    def test_parallel_requires_explicit_destination_before_ssh(self):
        import gate
        hosts = json.loads((gate.HERE/'hosts.json').read_text())
        row = dict(model='qwen3_5', tp=1, host='h100-node-a', gpus=[0], cpus='0-7', port=31000)
        with patch('parallel.ssh') as ssh:
            with self.assertRaisesRegex(ValueError, 'configure an SSH host'):
                parallel.validate([row], hosts)
            ssh.assert_not_called()
        hosts['h100-node-a']['host'] = 'configured-host'
        parallel.validate([row], hosts)

    def test_vision_reference_requires_configured_cuda_before_side_effects(self):
        import gate
        reference = load_module('glm_vision_reference', gate.HERE.parent/'upstream_reference/glm_vision_reference.py')
        with patch.dict(os.environ, {}, clear=True), patch.object(sys, 'argv',
                ['reference', '--model', 'unused', '--output', 'unused', '--upstream', 'unused']), \
             patch.object(Path, 'mkdir') as mkdir, patch.object(reference, 'freeze') as freeze, \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                reference.main()
            self.assertEqual(error.exception.code, 2)
            mkdir.assert_not_called()
            freeze.assert_not_called()

    def test_host_resource_defaults_and_explicit_overrides(self):
        from gate import host_resources, gpu_cpus, HERE
        hosts = json.loads((HERE/'hosts.json').read_text())
        for name, expected in (('h100-node-a', ('64-71,72-79', '0-63')),
                               ('h100-node-b', ('16-23,24-31', '64-127')),
                               ('b300', ('0-7,8-15', '32-63'))):
            args = SimpleNamespace(gpus=[2,3] if name == 'h100-node-b' else [0,1], any_gpus=0, cpus=None,
                                   build_cpus=None, claims=None, priority_dir=None)
            host_resources(args, hosts[name])
            self.assertEqual((args.cpus, args.build_cpus), expected)
            if name == 'b300':
                self.assertEqual(args.allowed_gpus, [0,1])
                self.assertEqual(str(args.claims), str(Path.home()/'gpu-claims.txt'))
                self.assertEqual(str(args.priority_dir), str(Path.home()/'gate/priority'))
                self.assertEqual(gpu_cpus([0,1,2,3], args.server_half),
                                 '0-7,8-15,16-23,24-31')
                with self.assertRaisesRegex(ValueError, 'server_cpu_range'):
                    gpu_cpus([4], args.server_half)
        args = SimpleNamespace(gpus=[0,1], any_gpus=2, cpus=None,
                               build_cpus=None, claims=None, priority_dir=None)
        host_resources(args, hosts['b300'])
        self.assertEqual(args.cpus, '0-31')
        args.cpus, args.build_cpus = '16-31', '40-47'
        args.claims, args.priority_dir = Path('custom-claims'), Path('custom-priority')
        host_resources(args, hosts['b300'])
        self.assertEqual((args.cpus, args.build_cpus), ('16-31', '40-47'))
        self.assertEqual((args.claims, args.priority_dir),
                         (Path('custom-claims'), Path('custom-priority')))

    def test_b300_cli_rejects_forbidden_gpus_before_side_effects(self):
        import gate
        for gpus in ('2,3', '0,2', '4,5', '0,4', 'any:3', 'any:4', 'any:5'):
            with patch('sys.argv', ['gate.py', '--models', 'glm5_next',
                       '--gpus', gpus, '--out', 'unused', '--host-profile', 'b300',
                       '--candidate', 'ref', '--vs-upstream']), \
                 patch('gate.Gate') as constructor, \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error: gate.main()
                self.assertEqual(error.exception.code, 2)
                constructor.assert_not_called()

    def test_b300_automatic_claim_cannot_use_idle_forbidden_gpus(self):
        from gate import HERE
        allowed = json.loads((HERE/'hosts.json').read_text())['b300']['allowed_gpus']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); claims = root/'claims'
            claims.write_text('GPUs 0,1 another lane\n')
            with patch('gate.idle_gpus', return_value={i:True for i in range(8)}):
                with self.assertRaisesRegex(RuntimeError, 'fewer than 2 free GPUs'):
                    with claim(claims, [0,1], 'test', pick=2, timeout=0,
                               allowed_gpus=allowed, priority_dir=root/'priority'):
                        self.fail('must not select idle GPUs 2-7')
            self.assertEqual(claims.read_text(), 'GPUs 0,1 another lane\n')

    def test_claim_restricts_automatic_selection_and_never_falls_outside_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); claims = root/'claims'; priority = root/'priority'
            claims.write_text('GPUs 0,1 another lane\n')
            with patch('gate.idle_gpus', return_value={i:True for i in range(8)}):
                with claim(claims, [0,1], 'test', pick=2, allowed_gpus=[0,1,2,3],
                           priority_dir=priority) as verify:
                    self.assertEqual(verify.gpus, [2,3]); verify()
                self.assertEqual(claims.read_text(), 'GPUs 0,1 another lane\n')
                claims.write_text('GPUs 0-3 another lane\n')
                with self.assertRaisesRegex(RuntimeError, 'fewer than 2 free GPUs'):
                    with claim(claims, [0,1], 'test', pick=2, timeout=0,
                               allowed_gpus=[0,1,2,3], priority_dir=priority):
                        self.fail('must not select the idle GPUs 4-7')
                for requested, pick in (([4],0), ([0,1,2,3,4],5)):
                    with self.assertRaisesRegex(ValueError, 'allowed_gpus'):
                        with claim(root/'unused', requested, 'test', pick=pick,
                                   allowed_gpus=[0,1,2,3], priority_dir=priority):
                            self.fail('must reject before touching the claim file')
                self.assertFalse((root/'unused').exists())

    def test_claim_uses_configured_priority_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); priority = root/'priority'; priority.mkdir()
            (priority/'tp4').write_text('GPUs 0,1 b3t\n')
            with patch('gate.idle_gpus', return_value={i:True for i in range(8)}):
                with claim(root/'claims', [0,1], 'test', pick=2,
                           allowed_gpus=[0,1,2,3], priority_dir=priority) as verify:
                    self.assertEqual(verify.gpus, [2,3]); verify()

    def test_standard_build_uses_shared_prefix_with_spaces(self):
        import gate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            harness = root/'harness'; harness.mkdir()
            for name in ('build.sh', 'build-env.sh', 'build_config.py'):
                shutil.copyfile(gate.HERE/name, harness/name)
            prefix = root/'shared deps/usr'
            for name in ('include', 'include/x86_64-linux-gnu', 'lib/x86_64-linux-gnu'):
                (prefix/name).mkdir(parents=True, exist_ok=True)
            (harness/'build-deps-prefix').write_text(str(prefix)+'\n')
            toolchain = root/'toolchain'
            bin_dir = toolchain/'venv/bin'; bin_dir.mkdir(parents=True)
            cmake = bin_dir/'cmake'
            cmake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$CMAKE_INCLUDE_PATH" "$CMAKE_LIBRARY_PATH" "$LD_LIBRARY_PATH" "$*"\n')
            cmake.chmod(0o755)
            (bin_dir/'python').symlink_to(sys.executable)
            source = root/'source'; source.mkdir()
            shutil.copyfile(gate.HERE.parents[1]/'CMakePresets.json', source/'CMakePresets.json')
            env = dict(os.environ, CMAKE_INCLUDE_PATH='/existing/include',
                       CMAKE_LIBRARY_PATH='/existing/lib', LD_LIBRARY_PATH='/existing/runtime')
            env.pop('QVAC_GRID_BUILD_DEPS_PREFIX', None)
            output = subprocess.check_output(['bash', str(harness/'build.sh'), str(source),
                                              str(toolchain)], env=env, text=True)
            self.assertIn(str(prefix/'include/x86_64-linux-gnu')+':'+str(prefix/'include')+':/existing/include', output)
            self.assertIn(str(prefix/'lib/x86_64-linux-gnu')+':'+str(prefix/'lib')+':/existing/lib', output)
            self.assertIn(str(prefix/'lib/x86_64-linux-gnu')+':'+str(prefix/'lib')+':/existing/runtime', output)
            self.assertIn('--preset release-sm90', output)
            self.assertIn('--target all -- -k 0', output)

    def test_missing_shared_prefix_fails_before_configure(self):
        import gate
        env = dict(os.environ, QVAC_GRID_BUILD_DEPS_PREFIX='/nonexistent-qvac-grid-deps')
        result = subprocess.run(['bash', str(gate.HERE/'build.sh'), 'unused', 'unused'],
                                env=env, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Missing build dependencies', result.stderr)

    def test_dependency_archive_hash_checked_before_extraction(self):
        import provision_build_deps
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'wrong.deb').write_bytes(b'corrupt archive')
            lock = root/'lock.json'
            lock.write_text(json.dumps([dict(url='https://unused/wrong.deb', sha256='0'*64)]))
            with patch('provision_build_deps.subprocess.run') as extract:
                with self.assertRaisesRegex(RuntimeError, 'SHA-256 mismatch'):
                    provision_build_deps.provision(root/'prefix', root, lock)
                extract.assert_not_called()

    def test_b300_nextn_profile_keeps_stock_sm10x_selection(self):
        import gate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            g = Gate(SimpleNamespace(profiles=gate.HERE/'profiles-b300-nextn.json',
                host_profile='b300', out=root/'out', root=root, cpus='0-15'))
            profile = g.profiles['glm5_next']
            self.assertEqual(profile['tp'], [2])
            self.assertEqual(profile['upstream_launches'], 2)
            self.assertFalse(profile['parity_pass_rate'])
            self.assertTrue(profile['parity_informational'])
            self.assertTrue(profile['speculative_counters'])
            self.assertEqual(profile['common'], ['--reasoning-parser', 'glm45',
                '--speculative-algorithm', 'NEXTN', '--speculative-num-steps', '3',
                '--speculative-eagle-topk', '1', '--speculative-num-draft-tokens', '4'])
            self.assertEqual(profile['native'], [])
            self.assertEqual(profile['upstream'], ['--trust-remote-code'])
            self.assertEqual(g.cuda_home, '/usr/local/cuda-13.2')

    def test_probe_retains_optional_speculative_counters(self):
        meta = dict(output_token_logprobs=[[0., 7]], output_top_logprobs=[[[0., 7]]],
                    spec_verify_ct=1, spec_accept_length=1., spec_accept_rate=0.)
        for speculative in (False, True):
            fields = meta if speculative else {k:v for k,v in meta.items() if not k.startswith('spec_')}
            response = io.BytesIO(json.dumps(dict(output_ids=[7], meta_info=fields)).encode())
            with patch('probe.urllib.request.urlopen', return_value=response):
                acceptance = []
                result = probe.request('http://unused', [1], outputs=1, acceptance=acceptance)
            self.assertEqual(set(result), {'output_ids', 'output_token_logprobs', 'output_top_logprobs'})
            self.assertEqual(len(acceptance), int(speculative))
            for key in ('spec_verify_ct', 'spec_accept_length', 'spec_accept_rate'):
                if speculative: self.assertEqual(acceptance[0][key], meta[key])

    def test_batch_probe_acceptance_tracks_each_prompt_without_changing_parity(self):
        rows = [dict(output_ids=[token], meta_info=dict(
            output_token_logprobs=[[0., token]], output_top_logprobs=[[[0., token]]],
            spec_verify_ct=count, spec_accept_length=1.))
            for token, count in ((7, 2), (8, 3))]
        acceptance = []
        with patch('probe.urllib.request.urlopen', return_value=io.BytesIO(json.dumps(rows).encode())):
            result = probe.request('http://unused', [[1], [2]], outputs=1,
                                   batch=True, acceptance=acceptance)
        self.assertEqual([row['input_ids'] for row in acceptance], [[1], [2]])
        self.assertEqual([row['output_ids'] for row in acceptance], [[7], [8]])
        self.assertEqual([row['spec_verify_ct'] for row in acceptance], [2, 3])
        self.assertTrue(all(set(row) == {'output_ids', 'output_token_logprobs',
                                       'output_top_logprobs'} for row in result))

    def test_probe_acceptance_groups_cells_and_excludes_warmup(self):
        acceptance = []
        def request(url, ids, outputs=64, acceptance=None, *, batch=False):
            rows = ids if batch else [ids]
            if acceptance is not None:
                acceptance.extend(dict(input_ids=row, spec_verify_ct=2, spec_accept_length=2.) for row in rows)
            result = dict(output_ids=[7], output_token_logprobs=[[0., 7]], output_top_logprobs=[[[0., 7]]])
            return [result for _ in rows] if batch else result
        with patch('probe.request', side_effect=request):
            result = probe.run('http://unused', [[1], [2]], lambda url: None, acceptance)
        self.assertEqual(len(result['1']), 2)
        self.assertEqual([row['concurrency'] for row in acceptance], [1, 1, 8, 8, 8, 8])
        self.assertEqual([row['cell'] for row in acceptance], ['1', '1', '8_async', '8_async', '8', '8'])
        self.assertEqual([row['input_ids'] for row in acceptance[:2]], [[1], [2]])

    def test_b300_image_profile_preserves_pin_dispatch_and_cadence(self):
        p = image_probe.profile('b300', 'glm5_next')
        self.assertEqual(p['tp'], 2)
        self.assertEqual(p['upstream_launches'], 2)
        self.assertTrue(p['tokens_informational'])
        self.assertEqual(p['concurrency'], [1, 4, 8])
        self.assertGreaterEqual(p['requests'], 20)
        for flag in ('--mm-attention-backend', '--attention-backend',
                     '--moe-runner-backend', '--kv-cache-dtype'):
            self.assertNotIn(flag, p['common'])
        # Native implements only the default stream interval (1).
        self.assertNotIn('--stream-interval', p['common'] + p['native'] + p['upstream'])
        # Both sides take SGLang's graph flags; native rejects --cuda-graph*.
        self.assertIn('--cuda-graph-bs-decode', p['common'])
        self.assertFalse([f for f in p['native'] if f.startswith('--cuda-graph')])
        self.assertEqual(p['common'][p['common'].index('--prefill-decode-interval') + 1], '2')

    def test_image_probe_checks_bytes_expansion_and_stream_completeness(self):
        media = {'a': dict(file='/opaque/image.png', sha256=hashlib.sha256(b'image').hexdigest())}
        case = dict(text='describe', images=['a', 'a'])
        with patch.object(Path, 'read_bytes', return_value=b'image'):
            body = image_probe.payload(case, media, 4, True)
            self.assertEqual(body['image_data'][0], body['image_data'][1])
        with patch.object(Path, 'read_bytes', return_value=b'changed'):
            with self.assertRaises(ValueError): image_probe.payload(case, media, 4, True)
        row = dict(output_ids=[1,2,3,4], meta_info=dict(prompt_tokens=16,
            completion_tokens=4, output_token_logprobs=[[-.1, x] for x in (1,2,3,4)]))
        first = dict(row, output_ids=[1,2], meta_info=dict(row['meta_info'], completion_tokens=2))
        data = b''.join(b'data: ' + json.dumps(r).encode() + b'\n\n' for r in (first, row)) + b'data: [DONE]\n\n'
        with patch.object(image_probe, 'request', return_value=io.BytesIO(data)):
            result = image_probe.generate('http://unused', body, 16)
            self.assertEqual(result['output_tokens'], 4)
            self.assertEqual(len(result['itl']), 2)
        with patch.object(image_probe, 'request', return_value=io.BytesIO(data)):
            with self.assertRaises(ValueError): image_probe.generate('http://unused', body, 17)
        row['meta_info']['output_token_logprobs'][0][0] = float('nan')
        body['stream'] = False
        with patch.object(image_probe, 'request', return_value=io.BytesIO(json.dumps(row).encode())):
            with self.assertRaises(ValueError): image_probe.generate('http://unused', body, 16)

    def test_b300_host_selects_default_sm10x_dispatch(self):
        import gate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for host in ('b300', 'h100-node-b'):
                args = SimpleNamespace(profiles=gate.HERE/'profiles.json', host_profile=host,
                    out=root/host, root=root, cpus='32-63', toolchain=root/'toolchain')
                g = Gate(args)
                preset = 'release-sm103' if host == 'b300' else 'release-sm90'
                self.assertEqual(g.build_preset, preset)
                self.assertEqual(g.build_directory(gate.HERE.parents[1]),
                    gate.HERE.parents[1]/('build-'+preset))
                profile = g.profiles['glm5_next']
                env = g.environment(root, [0,1,2,3], profile)
                if host == 'b300':
                    self.assertEqual(profile['tp'], [2,4])
                    self.assertEqual(profile['model'], str(Path.home()/'models/GLM-5.3-Flash-NVFP4'))
                    self.assertEqual(profile['common'], ['--reasoning-parser', 'glm45'])
                    self.assertEqual(profile['upstream_launches'], 2)
                    self.assertEqual(env['CUDA_HOME'], '/usr/local/cuda-13.2')
                    self.assertEqual(env['CUDA_PATH'], env['CUDA_HOME'])
                    self.assertTrue(env['PATH'].startswith('/usr/local/cuda-13.2/bin:'))
                else:
                    self.assertEqual(profile['tp'], [4])
                    self.assertIn('bfloat16', profile['common'])
                    self.assertEqual(profile['upstream_launches'], 10)
                    self.assertEqual(env['CUDA_HOME'], str(root/'toolchain/venv/lib/python3.12/site-packages/nvidia/cu13'))

    def test_build_configuration_uses_preset_geometry_and_inheritance(self):
        from build_config import build_config
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            presets = {'configurePresets': [
                dict(name='base', binaryDir='${sourceDir}/out/${presetName}',
                     cacheVariables={'QVAC_GRID_CUDA_ARCH': '90a'}),
                dict(name='other', cacheVariables={'QVAC_GRID_CUDA_ARCH': '120a'}),
                dict(name='candidate', inherits=['base','other'],
                     cacheVariables={'QVAC_GRID_CUDA_ARCH': {'type':'STRING','value':'103a'}})]}
            path = root/'CMakePresets.json'; path.write_text(json.dumps(presets))
            self.assertEqual(build_config(root, 'base'),
                dict(directory=str(root/'out/base'),cuda_arch='90a',torch_arch='9.0a'))
            self.assertEqual(build_config(root, 'candidate'),
                dict(directory=str(root/'out/candidate'),cuda_arch='103a',torch_arch='10.3a'))
            presets['configurePresets'][2].pop('cacheVariables')
            path.write_text(json.dumps(presets))
            self.assertEqual(build_config(root, 'candidate')['torch_arch'], '9.0a')
            with self.assertRaisesRegex(ValueError, 'missing CMake configure preset'):
                build_config(root, 'missing')
            presets['configurePresets'][0]['inherits'] = 'candidate'
            path.write_text(json.dumps(presets))
            with self.assertRaisesRegex(ValueError, 'cyclic'):
                build_config(root, 'candidate')

    def test_build_configuration_rejects_unresolved_or_automatic_targets(self):
        from build_config import build_config
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = dict(name='test', binaryDir='${sourceDir}/build',
                         cacheVariables={'QVAC_GRID_CUDA_ARCH': 'native'})
            path = root/'CMakePresets.json'
            path.write_text(json.dumps({'configurePresets':[entry]}))
            with self.assertRaisesRegex(ValueError, 'explicit QVAC_GRID_CUDA_ARCH'):
                build_config(root, 'test')
            entry['cacheVariables']['QVAC_GRID_CUDA_ARCH'] = '103a'
            entry['binaryDir'] = '$env{UNSET}/build'
            path.write_text(json.dumps({'configurePresets':[entry]}))
            with self.assertRaisesRegex(ValueError, 'unresolved macros'):
                build_config(root, 'test')

    def test_explicit_build_preset_overrides_host_and_reaches_builder(self):
        import gate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(profiles=gate.HERE/'profiles.json', host_profile='b300',
                out=root/'out', root=root, cpus='0-31', build_cpus='32-63',
                toolchain=root/'toolchain', build_preset='release-sm90')
            g = Gate(args)
            self.assertEqual(g.build_preset, 'release-sm90')
            argv = g.build_command(root/'source')
            self.assertEqual(argv[-5:], [root/'source', args.toolchain, 'release-sm90', '/usr/local/cuda-13.2', args.toolchain/'venv'])
            args.upstream_venv = root/'target-venv'
            self.assertEqual(g.build_command(root/'source')[-1], args.upstream_venv)
            args.build_venv = root/'explicit-build-venv'
            self.assertEqual(g.build_command(root/'source')[-1], args.build_venv)
            self.assertEqual(argv[:6], ['chrt','--idle','0','taskset','-c','32-63'])

    def test_build_script_selects_configured_target_and_cuda_libraries(self):
        import gate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'source'; source.mkdir()
            (source/'CMakePresets.json').write_bytes((gate.HERE.parents[1]/'CMakePresets.json').read_bytes())
            binaries = root/'target-venv/bin'; binaries.mkdir(parents=True)
            python = binaries/'python'
            python.write_text('''#!/bin/bash
if [[ "$1" == -c ]]; then printf '%s\\n' "$QVAC_TEST_SITE_PACKAGES"
else exec "$QVAC_TEST_PYTHON" "$@"; fi
''')
            python.chmod(0o755)
            cmake = binaries/'cmake'
            cmake.write_text('''#!/usr/bin/env python3
import json, os, sys
with open(os.environ['QVAC_TEST_BUILD_LOG'], 'a') as f:
    f.write(json.dumps(dict(argv=sys.argv[1:], env={key:os.environ[key] for key in
        ('CUDA_HOME','QVAC_GRID_CUDA_ROOT','TORCH_CUDA_ARCH_LIST','CMAKE_LIBRARY_PATH','TMPDIR')}))+'\\n')
''')
            cmake.chmod(0o755)
            libraries = root/'site packages/nvidia/cublas/lib'; libraries.mkdir(parents=True)
            for preset, arch in [('release-sm90','9.0a'), ('release-sm103','10.3a'),
                                 ('release-sm120','12.0a'), ('release-sm121','12.1a')]:
                log = root/(preset+'.jsonl')
                env = dict(os.environ, QVAC_TEST_SITE_PACKAGES=str(root/'site packages'),
                    QVAC_TEST_PYTHON=sys.executable, QVAC_TEST_BUILD_LOG=str(log),
                    CMAKE_LIBRARY_PATH='/existing/library', PYTHONDONTWRITEBYTECODE='1')
                env.pop('QVAC_GRID_BUILD_DEPS_PREFIX', None)  # a deployment prefix extends the path
                subprocess.run(['bash',str(gate.HERE/'build.sh'),str(source),str(root/'toolchain'),
                                preset,str(root/'cuda toolkit'),str(root/'target-venv')], env=env, check=True)
                calls = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertEqual(calls[0]['argv'][:2], ['--preset',preset])
                self.assertIn('-DPython3_EXECUTABLE='+str(root/'target-venv/bin/python'), calls[0]['argv'])
                self.assertEqual(calls[1]['argv'][:2], ['--build',str(source/('build-'+preset))])
                for call in calls:
                    self.assertEqual(call['env']['CUDA_HOME'],str(root/'cuda toolkit'))
                    self.assertEqual(call['env']['QVAC_GRID_CUDA_ROOT'],call['env']['CUDA_HOME'])
                    self.assertEqual(call['env']['TORCH_CUDA_ARCH_LIST'],arch)
                    self.assertEqual(call['env']['CMAKE_LIBRARY_PATH'],str(libraries)+':/existing/library')
                    self.assertEqual(call['env']['TMPDIR'],str(source/'scratch'))

    def test_custom_profiles_ignore_host_model_and_flag_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            custom = {'glm5_next': dict(model='/custom/checkpoint', tp=[1], common=['--custom'])}
            path = root/'custom.json'; path.write_text(json.dumps(custom))
            g = Gate(SimpleNamespace(profiles=path, host_profile='b300',
                out=root/'out', root=root, cpus='32-63'))
            self.assertEqual(g.profiles, custom)

    def test_reference_ranges_partition_cache_indices(self):
        from gate import upstream_indices
        self.assertEqual(list(upstream_indices(10,0,5))+list(upstream_indices(10,5,10)),list(range(10)))
        self.assertEqual(list(upstream_indices(10)),list(range(10)))
        for first, stop in ((-1,5),(0,0),(5,5),(0,11)):
            with self.assertRaises(ValueError): upstream_indices(10,first,stop)

    def test_reference_only_cli_rejects_candidate_and_range_misuse(self):
        import gate
        for flags in (['--upstream-only', '--vs-upstream'],
                      ['--upstream-only', '--startup-timeout', '0'],
                      ['--upstream-only', '--startup-timeout', '-1'],
                      ['--upstream-only', '--startup-timeout', 'nan'],
                      ['--upstream-only', '--startup-timeout', 'inf'],
                      ['--upstream-only', '--candidate-repeats', '3'],
                      ['--vs-upstream', '--candidate', 'ref', '--upstream-start', '5'],
                      ['--vs-upstream', '--candidate', 'ref', '--upstream-stop', '10']):
            with patch('sys.argv', ['gate.py', '--models', 'glm5_next',
                       '--gpus', 'any:4', '--out', 'unused', *flags]), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error: gate.main()
                self.assertEqual(error.exception.code, 2)

    def test_any_gpu_claim_honors_waiting_gate_priority(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory); priority=home/'gate/priority'; priority.mkdir(parents=True)
            (priority/'coordinator').write_text('GPUs 0,1 coordinator gate\n')
            claims=home/'claims'
            with patch('gate.Path.home',return_value=home),patch('gate.idle_gpus',return_value={i:True for i in range(4)}):
                with claim(claims,[0,1],'reference-test',pick=2) as verify:
                    self.assertEqual(verify.gpus,[2,3]); verify()
                self.assertEqual(claims.read_text(),'')

    @patch.object(Gate, "reference_identity", lambda self: {"test": "isolated-environment"})
    def test_reference_collection_never_prepares_native(self):
        from gate import PIN
        with tempfile.TemporaryDirectory() as directory:
            g=Gate.__new__(Gate)
            g.a=SimpleNamespace(upstream_source=Path(directory),upstream_venv=Path(directory),
                models='glm5_next',tp=4,gpus=[0,1,2,3],claims=Path(directory)/'claims',
                owner='reference-test',any_gpus=4,auto_cpus=True,server_half=(0,64),
                repo=Path(directory),upstream_launches=None,upstream_start=5,upstream_stop=10)
            g.profiles={'glm5_next':dict(model=directory,tp=[4],upstream_launches=10)}
            g.report={}; g.save=Mock(); g.quick_model=Mock()
            g.prepare=Mock(side_effect=AssertionError('reference collector must never build native'))
            g.cpu=Mock(side_effect=AssertionError('reference collector must never run native CTest'))
            @contextlib.contextmanager
            def fake_claim(*args,**kwargs):
                verify=Mock(); verify.gpus=[4,5,6,7]; yield verify
            with patch('gate.capture',return_value=PIN),patch('gate.claim',fake_claim):
                # save() normally computes status; no native comparison is a
                # reference-collection PASS, never a native qualification.
                g.save.side_effect=lambda:g.report.update(status='PASS')
                self.assertEqual(g.collect_upstream(0),0)
            g.prepare.assert_not_called(); g.cpu.assert_not_called()
            g.quick_model.assert_called_once()
            self.assertEqual(g.a.cpus,'32-39,40-47,48-55,56-63')
            self.assertEqual(g.report['mode'],'upstream-reference-only')

    def test_pass_rates_original_criterion_and_prompt_isolation(self):
        from gate import parity_pass_rates, upstream_leave_one_out
        refs = [self.fixture() for _ in range(3)]
        # Endpoints fail against the other two; the middle launch passes.
        for reference, value in zip(refs, (0., .1, .2)):
            reference['1'][0]['output_token_logprobs'][0][0] = value
        upstream = upstream_leave_one_out(refs, .05)
        self.assertEqual(upstream['C1/0']['launch_passes'], [False, True, False])
        self.assertEqual(upstream['C1/0']['rate'], 1/3)
        self.assertEqual(upstream['C1/1']['rate'], 1.)
        good, bad = copy.deepcopy(refs[1]), copy.deepcopy(refs[1])
        bad['1'][0]['output_token_logprobs'][0][0] = .3
        passed, rows = parity_pass_rates(refs, [bad, good, bad], .05)
        self.assertTrue(passed)  # Equality of 1/3 and 1/3 passes exactly.
        self.assertEqual(rows['C1/0']['candidate']['launch_passes'], [False, True, False])
        self.assertFalse(parity_pass_rates(refs, [bad]*3, .05)[0])
        # One failing field fails that whole launch/prompt, not an average of fields.
        good['1'][0]['output_top_logprobs'][0][0][1] = 999
        self.assertFalse(parity_pass_rates(refs, [bad, good, bad], .05)[0])
        stable_bad = copy.deepcopy(refs[1]); stable_bad['1'][1]['output_ids'][0] = 999
        self.assertFalse(parity_pass_rates(refs, [refs[1], stable_bad, refs[1]], .05)[0])
        c8_bad = copy.deepcopy(refs[1]); c8_bad['8'][0]['output_ids'][0] = 999
        passed, rows = parity_pass_rates(refs, [c8_bad], .05)
        self.assertTrue(passed)
        self.assertFalse(rows['C8/0']['passed'])
        self.assertTrue(rows['C8/0']['informative'])

    def test_pass_rates_edges_and_cache(self):
        from gate import parity_pass_rates, upstream_leave_one_out, cached_upstream_rates, candidate_launches
        a = self.fixture()
        self.assertTrue(parity_pass_rates([a]*10, [a]*3, .05)[0])
        with self.assertRaises(ValueError): upstream_leave_one_out([a]*2)
        with self.assertRaises(ValueError): parity_pass_rates([a]*3, [])
        malformed = copy.deepcopy(a); malformed['1'].pop()
        with self.assertRaises(ValueError): parity_pass_rates([a]*3, [malformed])
        for value in (float('nan'), float('inf'), None):
            invalid = copy.deepcopy(a); invalid['1'][0]['output_token_logprobs'][0][0] = value
            with self.assertRaises(ValueError): upstream_leave_one_out([a, invalid, a])
        # Each launch has a unique outlier field: every LOO prompt fails.
        refs = [copy.deepcopy(a) for _ in range(3)]
        refs[0]['1'][0]['output_ids'][0] = 999
        refs[1]['1'][0]['output_token_logprobs'][0][0] = 1.
        refs[2]['1'][0]['output_top_logprobs'][0][0][1] = 999
        self.assertEqual(upstream_leave_one_out(refs)['C1/0']['passes'], 0)
        self.assertTrue(parity_pass_rates(refs, [a])[0])
        self.assertEqual(candidate_launches(SimpleNamespace(), {}), 1)
        self.assertEqual(candidate_launches(SimpleNamespace(), {'candidate_repeats':3}), 3)
        self.assertEqual(candidate_launches(SimpleNamespace(candidate_repeats=5), {'candidate_repeats':3}), 5)
        for n in (0, -1, True, 1.5):
            with self.assertRaises(ValueError): candidate_launches(SimpleNamespace(candidate_repeats=n), {})
        with tempfile.TemporaryDirectory() as directory:
            path, rates = cached_upstream_rates(Path(directory), refs, .05)
            saved = json.loads(path.read_text())
            self.assertEqual(saved['prompts'], rates)
            self.assertEqual(saved['reference_launches'], 3)
            same, _ = cached_upstream_rates(Path(directory), refs, .05)
            expanded, _ = cached_upstream_rates(Path(directory), refs+[a], .05)
            tolerance, _ = cached_upstream_rates(Path(directory), refs, .01)
            changed, _ = cached_upstream_rates(Path(directory), [a]*3, .05)
            self.assertEqual(path, same)
            self.assertEqual(len({path, expanded, tolerance, changed}), 4)

    def test_pass_rate_markdown(self):
        from gate import parity_pass_rates
        with tempfile.TemporaryDirectory() as directory:
            g = Gate.__new__(Gate); g.out = Path(directory)
            _, prompts = parity_pass_rates([self.fixture()]*10, [self.fixture()]*3, .05)
            g.checks = {'deepseek/tokens-logprobs':dict(status='PASS', prompts=prompts)}
            g.report = dict(complete=True, checks=g.checks)
            g.save()
            md = (g.out/'gate.md').read_text()
            self.assertIn('| C1/0 | 3/3 (100.0%) | 10/10 (100.0%) | PASS |', md)
            self.assertIn('PASS (informational)', md)

    def test_candidate_repeats_cli(self):
        import gate
        for flags in (['--candidate-repeats','0','--vs-upstream'],
                      ['--candidate-repeats','-1','--vs-upstream'],
                      ['--candidate-repeats','3','--base','main']):
            with patch('sys.argv', ['gate.py','--candidate','ref','--models','deepseek_v4',
                       '--gpus','0','--out','unused', *flags]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error: gate.main()
                self.assertEqual(error.exception.code, 2)
        profile = json.loads(Path(gate.HERE/'profiles.json').read_text())
        self.assertEqual(profile['deepseek_v4']['upstream_launches'], 10)
        self.assertEqual(profile['deepseek_v4']['candidate_repeats'], 10)
        self.assertTrue(profile['deepseek_v4']['parity_pass_rate'])
        self.assertEqual(profile['glm5_next']['upstream_launches'], 10)
        self.assertEqual(profile['glm5_next']['candidate_repeats'], 3)
        self.assertTrue(profile['glm5_next']['parity_pass_rate'])
        for name in ('qwen3_5', 'qwen4_exp'):
            self.assertEqual(gate.candidate_launches(SimpleNamespace(), profile[name]), 1)
            self.assertFalse(profile[name].get('parity_pass_rate',False))

    def test_logprob_json_number_encoding(self):
        from gate import parity_distance, parity_references
        # Captured P7 step 30: integer zero must not add a discrete mismatch.
        a, b = [[0, 582, None]], [[-0.0003793711948674172, 361, None]]
        for field, x, y in (('output_token_logprobs', a, b),
                            ('output_top_logprobs', [a], [b])):
            self.assertEqual(parity_distance(field, x, y),
                             (1, 0.0003793711948674172))
            self.assertEqual(parity_distance(field, x, y),
                             parity_distance(field, y, x))
        self.assertEqual(parity_distance('output_token_logprobs', [[0, 1]], [[-1, 1]]), (0, 1.))
        self.assertEqual(parity_distance('output_ids', [0], [-1]), (1, 0.))
        for score in (float('nan'), float('inf'), None, True):
            with self.assertRaises(ValueError):
                parity_distance('output_token_logprobs', [[0, 1]], [[score, 1]])
        refs = [self.fixture() for _ in range(5)]
        integer = copy.deepcopy(refs[0])
        for mode in ('1', '8'):
            for response in integer[mode]:
                for row in response['output_token_logprobs']:
                    row[0] = int(row[0])
                for step in response['output_top_logprobs']:
                    for row in step:
                        row[0] = int(row[0])
        self.assertEqual(parity_references(refs, [integer], False),
                         parity_references(refs, [refs[0]], False))
        for field in ('output_token_logprobs', 'output_top_logprobs'):
            inside = copy.deepcopy(refs[0]); outside = copy.deepcopy(refs[0])
            inside['1'][0][field] = [[-0.01, 1]] if field == 'output_token_logprobs' else [[[-0.01, 1]]]
            outside['1'][0][field] = [[-0.06, 1]] if field == 'output_token_logprobs' else [[[-0.06, 1]]]
            zero = copy.deepcopy(integer)
            zero['1'][0][field] = [[0, 1]] if field == 'output_token_logprobs' else [[[0, 1]]]
            self.assertTrue(parity_references([inside] * 5, [zero], True, 0.05)[0])
            self.assertFalse(parity_references([outside] * 5, [zero], True, 0.05)[0])

    def test_all_reference_pairs_preserve_two_launch_criterion(self):
        from gate import parity_references
        a = self.fixture()
        b = copy.deepcopy(a)
        b['1'][0]['output_token_logprobs'][0][0] += 0.2
        for spread in (False, True):
            self.assertEqual(parity(a, b, [a], spread, 0.05),
                             parity_references([a, b], [a], spread, 0.05))
        # The middle launch supplies the spread; endpoints alone miss it.
        refs = [a, a, b, a, a]
        passed, fields = parity_references(refs, [b], True, 0.05)
        self.assertTrue(passed)
        row = fields['C1/0/output_token_logprobs']
        self.assertAlmostEqual(row['base_spread'][1], 0.2)
        self.assertEqual(len(row['candidate_distances']), 5)
        outside = copy.deepcopy(b)
        outside['1'][0]['output_token_logprobs'][0][0] += 0.01
        self.assertFalse(parity_references(refs, [outside], True, 0.05)[0])
        stable = copy.deepcopy(a)
        stable['1'][1]['output_ids'][0] = 999
        self.assertFalse(parity_references(refs, [stable], True, 0.05)[0])
        with self.assertRaises(ValueError): parity_references([a], [a], True)
        with self.assertRaises(ValueError): parity_references(refs, [], True)
        incomplete = copy.deepcopy(a); incomplete['8'].pop()
        with self.assertRaises(ValueError): parity_references([a, incomplete, a], [a], True)

    @patch.object(Gate, "reference_identity", lambda self: {"test": "isolated-environment"})
    def test_upstream_launch_cache_expansion(self):
        import gate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            g = Gate.__new__(Gate)
            g.a = SimpleNamespace(gpus=[0], repo=root, root=root, port=32137,
                cpus='0-7', upstream_venv=root, vs_upstream=True, logprob_tol=0.05,
                memory_tol=1.05, upstream_launches=None)
            g.report = {}; g.verify_claim = Mock(); g.environment = lambda *args: {}
            g.build_preset = 'release-sm103'
            (root/'candidate').mkdir()
            (root/'candidate/CMakePresets.json').write_bytes((gate.HERE.parents[1]/'CMakePresets.json').read_bytes())
            g.check = Mock()
            starts = []
            startup_message = ['collective initialization succeeded']
            def start(argv, log, env):
                starts.append(argv)
                if '--artifacts' not in argv:
                    upstream_log = Path(log).parent/'upstream/server.log'
                    upstream_log.parent.mkdir()
                    upstream_log.write_text(startup_message[0])
            benchmark = SimpleNamespace(MemorySampler=lambda *a, **k:
                contextlib.nullcontext(SimpleNamespace(peak_mib={'0':100}, gpu_identity={'0':'GPU-zero'})), flush_upstream=Mock())
            traffic = SimpleNamespace(healthy=lambda url:False,
                start=start, stop=Mock(),
                wait_healthy=Mock(), get_json=lambda *a:{}, matched_native_args=lambda info,argv:argv)
            probe_module = SimpleNamespace(TEXTS=['fixed'], PARITY_SCHEMA=probe.PARITY_SCHEMA,
                                           run=lambda *a,**k:self.fixture())
            def command(argv,*args,**kwargs):
                if '-c' in argv:
                    Path(argv[-2]).write_text('[[1]]'); Path(argv[-1]).write_text('[1]')
                else:
                    concurrency = int(argv[argv.index('--concurrency')+1])
                    record = dict(workload={}, prompt_sha256=['same'], metrics={
                        'median_prefill_tokens_per_second':100,
                        'median_decode_tokens_per_second':100,
                        'aggregate_output_tokens_per_second':100},
                        runs=[dict(wall_seconds=1,requests=[dict(output_ids=[1])]*concurrency)]*20)
                    gate.write(Path(argv[argv.index('--output')+1]),record)
            profile = dict(common=[], native=[], upstream=[], model='model', spread=True,
                           upstream_launches=5)
            for iteration, override, expected_new, expected_refs, repeats, rate_mode in (
                    (0,None,6,5,None,False), (1,None,1,5,None,False),
                    (2,7,3,7,None,False), (3,7,3,7,None,True),
                    (4,7,2,7,2,True)):
                g.out = root/str(iteration); g.out.mkdir(); g.a.upstream_launches = override
                g.a.candidate_repeats = repeats
                if iteration: g.a.startup_timeout = 7200
                profile.update(parity_pass_rate=rate_mode, candidate_repeats=3 if rate_mode else 1)
                starts.clear(); g.check.reset_mock(); traffic.wait_healthy.reset_mock()
                with patch('gate.load_module',side_effect=[benchmark,traffic,probe_module]), \
                     patch('gate.command',side_effect=command):
                    g.quick_model('deepseek_v4',profile,1,{'candidate':root/'candidate'})
                self.assertEqual(len(starts),expected_new)
                for argv in starts:
                    if '--artifacts' in argv:
                        self.assertEqual(argv[argv.index('--artifacts')+1],
                                         str(root/'candidate/build-release-sm103/artifacts'))
                self.assertEqual([call.args[3] for call in traffic.wait_healthy.call_args_list],
                                 [7200 if iteration else 1800] * expected_new)
                check = g.check.call_args_list[0]
                self.assertTrue(check.args[1])
                self.assertEqual(check.kwargs['reference_launches'],expected_refs)
                self.assertEqual(len(check.kwargs['fields']['C1/0/output_ids']['candidate_distances']),
                                 expected_refs * (repeats or (3 if rate_mode else 1)))
                if rate_mode:
                    self.assertEqual(check.kwargs['prompts']['C1/0']['upstream']['total'], expected_refs)
                    self.assertEqual(check.kwargs['candidate_repeats'], repeats or 3)
                    self.assertTrue(Path(check.kwargs['upstream_rates_cache']).exists())
            # A pass-rate profile must still collect only its requested cache
            # partition in reference-only mode, without any native launch.
            g.out = root/'reference-only'; g.out.mkdir()
            g.a.vs_upstream = False; g.a.upstream_only = True
            g.a.upstream_start = 2; g.a.upstream_stop = 5
            starts.clear(); g.check.reset_mock()
            with patch('gate.load_module',side_effect=[benchmark,traffic,probe_module]), \
                 patch('gate.command',side_effect=command):
                g.quick_model('deepseek_v4',profile,1,{'candidate':root/'candidate'})
            self.assertEqual(starts, [])
            g.check.assert_called_once_with('deepseek_v4-tp1/upstream-reference', True,
                indices=[2,3,4], cache_key=g.check.call_args.kwargs['cache_key'], launches=3)
            self.assertEqual(sorted(p.name for p in (g.out/'deepseek_v4-tp1').glob('upstream-*')),
                             ['upstream-2','upstream-3','upstream-4'])
            # Matching cache identity cannot excuse a degraded startup.
            cached_log = next((root/'upstream-cache').glob('*/upstream-2/upstream/server.log'))
            cached_log.write_text('Setup Custom allreduce failed with UUID parsing error')
            g.out = root/'bad-cache'; g.out.mkdir(); starts.clear()
            with patch('gate.load_module',side_effect=[benchmark,traffic,probe_module]), \
                 patch('gate.command',side_effect=command):
                with self.assertRaisesRegex(ValueError, 'collective initialization failed'):
                    g.quick_model('deepseek_v4',profile,1,{'candidate':root/'candidate'})
            self.assertEqual(starts, [])
            # A healthy HTTP endpoint with failed fusion is rejected before probes.
            g.a.root = root/'fresh-cache'
            g.out = root/'bad-startup'; g.out.mkdir()
            startup_message[0] = 'Failed to initialize FlashInfer workspace: AF_UNIX path too long'
            probe_module.run = Mock(side_effect=AssertionError('degraded oracle measured'))
            with patch('gate.load_module',side_effect=[benchmark,traffic,probe_module]), \
                 patch('gate.command',side_effect=command):
                with self.assertRaisesRegex(ValueError, 'collective initialization failed'):
                    g.quick_model('deepseek_v4',profile,1,{'candidate':root/'candidate'})
            probe_module.run.assert_not_called()

    def test_quick_thresholds(self):
        from gate import quick_verdict
        self.assertTrue(quick_verdict([95],[100])['passed'])
        self.assertFalse(quick_verdict([94.9],[100])['passed'])
        self.assertTrue(quick_verdict([1,100,100],[100])['passed'])
        self.assertTrue(quick_verdict([100],[100],peak=True)['passed'])
        self.assertTrue(quick_verdict([101],[100],peak=True)['passed'])
        self.assertFalse(quick_verdict([101.1],[100],peak=True)['passed'])
        for value in (0,float('nan'),float('inf')):
            with self.assertRaises(ValueError): quick_verdict([value],[100])

    @patch.object(Gate, "reference_identity", lambda self: {"test": "isolated-environment"})
    def test_quick_only_runs_requested_checks(self):
        root=Path(__file__).resolve().parents[2]
        g=Gate.__new__(Gate)
        g.a=SimpleNamespace(quick=True,models='model',tp=1,gpus=[6,7],kernel_trace=False,
            base='main',candidate='main',claims=root/'unused',owner='test')
        g.out=root; g.profiles={'model':dict(model=str(root),tp=[1])}
        g.checks={};g.report={'status':'PASS'};g.save=lambda:None
        g.check=Mock();g.prepare=Mock(return_value=root);g.cpu=Mock(return_value={'cpu':'passed'})
        g.model=Mock(side_effect=AssertionError('full gate called'));g.quick_model=Mock()
        with patch('gate.claim') as claimed,patch('gate.wait_for_load') as load, \
             patch('gate.capture',side_effect=AssertionError('upstream inspected')), \
             patch('gate.load_module',side_effect=AssertionError('extra policy inspected')):
            self.assertEqual(g.run(),0)
            load.assert_called_once();claimed.assert_called_once_with(g.a.claims,[6,7],'test',pick=0,
                allowed_gpus=None,priority_dir=None)
        g.quick_model.assert_called_once();self.assertEqual(g.cpu.call_count,2)
        self.assertEqual(set(g.checks),{'build/base','build/candidate','cpu',
            'model-tp1/tokens-logprobs','model-tp1/performance','model-tp1/peak-memory'})

    @patch.object(Gate, "reference_identity", lambda self: {"test": "isolated-environment"})
    def test_quick_launch_lifecycle_and_short_cells(self):
        import gate
        scratch=Path(tempfile.mkdtemp(prefix='gate-test-', dir=Path(__file__).parent))
        try:
            for spread in (False,True):
                with tempfile.TemporaryDirectory(dir=scratch) as directory:
                    root=Path(directory);g=Gate.__new__(Gate)
                    g.a=SimpleNamespace(gpus=[6,7],repo=root,port=32137,cpus='64-79',upstream_venv=root)
                    g.out=root;g.report={};g.verify_claim=Mock();g.environment=lambda *args:{}
                    g.build_preset = 'release-sm90'
                    for side in ('base','candidate'):
                        (root/side).mkdir()
                        (root/side/'CMakePresets.json').write_bytes((gate.HERE.parents[1]/'CMakePresets.json').read_bytes())
                    g.check=Mock(); events=[]
                    memory=SimpleNamespace(peak_mib={'6':100}, gpu_identity={'6':'GPU-six'})
                    benchmark=SimpleNamespace(MemorySampler=lambda *a,**k:contextlib.nullcontext(memory),flush_upstream=Mock())
                    traffic=SimpleNamespace(healthy=lambda url:False,
                        start=lambda *a:events.append('start'),stop=lambda *a:events.append('stop'),
                        wait_healthy=Mock(),get_json=lambda *a:{})
                    probe=SimpleNamespace(TEXTS=['fixed'],PARITY_SCHEMA='ordered-c8-v2',
                                          run=lambda *a,**k:self.fixture())
                    def command(argv,*args,**kwargs):
                        if '-c' in argv:
                            Path(argv[-2]).write_text('[[1]]');Path(argv[-1]).write_text('[1]')
                        else:
                            self.assertEqual(argv[-1],'native')
                            self.assertEqual(argv[argv.index('--generated-tokens')+1],'256')
                            concurrency=int(argv[argv.index('--concurrency')+1])
                            repeats=int(argv[argv.index('--repeats')+1])
                            self.assertEqual(repeats,3 if concurrency==8 else 20)
                            events.append('cell')
                            record=dict(workload={},prompt_sha256=['same'],metrics={
                                'median_prefill_tokens_per_second':100,'median_decode_tokens_per_second':100,
                                'aggregate_output_tokens_per_second':100},runs=[dict(wall_seconds=1,
                                    requests=[dict(output_ids=[1]) for _ in range(concurrency)]) for _ in range(repeats)])
                            gate.write(Path(argv[argv.index('--output')+1]),record)
                    with patch('gate.load_module',side_effect=[benchmark,traffic,probe]), \
                         patch('gate.command',side_effect=command), \
                         patch('gate.wait_for_load',side_effect=AssertionError('extra load wait')):
                        g.quick_model('test',dict(common=[],native=[],model='model',spread=spread),1,
                                      {'base':root/'base','candidate':root/'candidate'})
                    self.assertEqual(events,['start','cell','cell','cell','stop']*(4 if spread else 2))
                    self.assertEqual([c.args[0].split('/')[-1] for c in g.check.call_args_list],
                                     ['tokens-logprobs','performance','peak-memory'])
                    self.assertTrue(all(c.args[1] for c in g.check.call_args_list))
                    events.clear()
                    g.out = root/'informational'; g.out.mkdir()
                    g.check.reset_mock()
                    def differing_probe(*args, **kwargs):
                        result = self.fixture()
                        if events.count('start') > (2 if spread else 1):
                            result['1'][0]['output_ids'][0] = 999
                        return result
                    probe.run = differing_probe
                    with patch('gate.load_module',side_effect=[benchmark,traffic,probe]), \
                         patch('gate.command',side_effect=command):
                        g.quick_model('test',dict(common=[],native=[],model='model',spread=spread,
                            parity_informational=True),1,{'base':root/'base','candidate':root/'candidate'})
                    check = g.check.call_args_list[0]
                    self.assertTrue(check.args[1])
                    self.assertFalse(check.kwargs['observed_passed'])
                    self.assertFalse(check.kwargs['fields']['C1/0/output_ids']['passed'])
                    events.clear()
                    g.out = root/'failed-probe'; g.out.mkdir()
                    probe.run=Mock(side_effect=RuntimeError('probe failed'))
                    with patch('gate.load_module',side_effect=[benchmark,traffic,probe]), \
                         patch('gate.command',side_effect=command):
                        with self.assertRaisesRegex(RuntimeError,'probe failed'):
                            g.quick_model('failure',dict(common=[],native=[],model='model',spread=spread),1,
                                          {'base':root/'base','candidate':root/'candidate'})
                    self.assertEqual(events,['start','stop'])
        finally: scratch.rmdir()

    def test_idle_gpu_driver_reservation(self):
        from gate import idle_gpus
        rows = ('0, GPU-a, 4, 0\n1, GPU-b, 511, 0\n'
                '2, GPU-c, 512, 0\n3, GPU-d, 0, 1\n4, GPU-e, 0, 0')
        with patch('gate.capture', side_effect=[rows, 'GPU-e\n']) as capture:
            self.assertEqual(idle_gpus(), {0: True, 1: True, 2: False,
                                           3: False, 4: False})
        self.assertIn('--query-compute-apps=gpu_uuid', capture.call_args.args[0])

    def test_claim_waits_then_releases(self):
        scratch=Path(tempfile.mkdtemp(prefix='gate-test-', dir=Path(__file__).parent))
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                path=Path(directory)/'claims';path.write_text('6,7 held for merge gate\n')
                with patch('gate.Path.home', return_value=Path(directory)), \
                     patch('gate.time.sleep',side_effect=lambda _:path.write_text('')) as sleep, \
                     patch('gate.capture',side_effect=lambda argv:
                           '' if '--query-compute-apps=gpu_uuid' in argv
                           else '6, GPU-six, 4, 0\n7, GPU-seven, 4, 0'):
                    with claim(path,[6,7],'test') as verify: verify()
                sleep.assert_called_once_with(60)
                self.assertEqual(path.read_text(),'')
        finally: scratch.rmdir()


    def test_distribution_launch_counts_and_stable_regression(self):
        a=self.fixture()
        with self.assertRaisesRegex(ValueError,'four launches'):
            parity_distributions([a,a],[a,a,a])
        self.assertTrue(parity_distributions([a,a,a,a],[a,a,a,a])[0])
        b=copy.deepcopy(a); b['1'][0]['output_ids'][0]=9
        self.assertFalse(parity_distributions([a,a,a,a],[b,b,b,b])[0])

    def test_distribution_median_not_single_extreme(self):
        a=self.fixture(); b=copy.deepcopy(a); c=copy.deepcopy(a)
        b['1'][0]['output_token_logprobs'][0][0]=1.
        c['1'][0]['output_token_logprobs'][0][0]=2.
        self.assertTrue(parity_distributions([a,b,c,a],[a,b,c,a])[0])
        d=copy.deepcopy(a); d['1'][0]['output_token_logprobs'][0][0]=10.
        self.assertFalse(parity_distributions([a,b,c,a],[d,d,d,d])[0])
        # One outlier must not decide the distribution's median.
        self.assertTrue(parity_distributions([a,b,c,a],[a,b,d,a])[0])

    def test_upstream_guard_prevents_accumulating_losses(self):
        result=upstream_verdict([106,106],[104,104],[100,100])
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['candidate_main'],106/104)
        self.assertEqual(result['candidate_upstream'],1.06)
        self.assertTrue(upstream_verdict([106,106],[102,106],[100,100])['passed'])
        self.assertFalse(upstream_verdict([94,94],[96,96],[100,100],True)['passed'])
        self.assertTrue(upstream_verdict([120,120],[120,120],[100,100])['passed'])
        self.assertFalse(upstream_verdict([130,130],[120,120],[100,100])['passed'])
        with self.assertRaises(ValueError): upstream_verdict([100],[100],[])

    def test_upstream_recordings_fail_closed(self):
        scratch=Path(tempfile.mkdtemp(prefix='gate-test-', dir=Path(__file__).parent))
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                root=Path(directory)
                record=dict(workload={'length':512},prompt_sha256=['same'],
                    metrics={'aggregate_output_tokens_per_second':1.},
                    runs=[dict(wall_seconds=1.,requests=[dict(output_ids=[1])]) for _ in range(50)])
                for launch in ('0-base','upstream-0','upstream-1'):
                    (root/launch).mkdir()
                    for cell in ('C1','C8','prefill4K'):
                        (root/launch/(cell+'.json')).write_text(json.dumps(record))
                comparisons={cell+'.aggregate_output_tokens_per_second':
                    dict(candidate=[1.,1.],base=[1.,1.],base_uncertainty_spread=0.)
                    for cell in ('C1','C8','prefill4K')}
                self.assertTrue(all(v['passed'] for v in upstream_performance(root,comparisons).values()))
                path=root/'upstream-1/C8.json'
                for key,value,pattern in [('workload',{},'workloads'),
                                           ('prompt_sha256',['different'],'workloads'),
                                           ('runs',record['runs'][:49],'50 upstream')]:
                    changed=dict(record); changed[key]=value; path.write_text(json.dumps(changed))
                    with self.assertRaisesRegex(ValueError,pattern): upstream_performance(root,comparisons)
                path.unlink()
                with self.assertRaises(FileNotFoundError): upstream_performance(root,comparisons)
        finally: scratch.rmdir()

    def test_parity_extension_preserves_other_failures_and_original(self):
        scratch=Path(tempfile.mkdtemp(prefix='gate-test-', dir=Path(__file__).parent))
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                root=Path(directory).resolve(); source=root/'prior.json'
                raw=root/'raw'; model=raw/'model'; model.mkdir(parents=True)
                trees={}
                for side in ('base','candidate'):
                    build=root/side; build.mkdir(); binary=build/'qvac_grid_server'; binary.write_bytes(b'binary')
                    trees[side]=dict(build=str(build),source=str(build),binary_sha256=hashlib.sha256(b'binary').hexdigest())
                for i,side in enumerate(('base','candidate','candidate','base','candidate','base')):
                    run=model/f'{i}-{side}'; run.mkdir()
                    (run/'parity.json').write_text(json.dumps(self.fixture()))
                    (run/'command.json').write_text(json.dumps(dict(argv=[trees[side]['build']+'/qvac_grid_server','--port','12345'],environment={})))
                (model/'prompts.json').write_text('[]')
                report=dict(complete=True,raw_root=str(raw),trees=trees,cpu_affinity='0',
                    profiles={'model':dict(spread=True,gpus=[0])},checks={'cpu':dict(status='FAIL'),
                    'model/tokens-logprobs':dict(status='FAIL')})
                source.write_text(json.dumps(report)); original=source.read_bytes()
                traffic=SimpleNamespace(healthy=lambda url:False,start=lambda *args:object(),
                                        wait_healthy=lambda *args:None,get_json=lambda url:{},stop=lambda server:None)
                modules={'traffic_parity':traffic,'refactor_probe':SimpleNamespace(run=lambda *args,**kwargs:self.fixture()),
                         'benchmark_gate':SimpleNamespace(flush_upstream=lambda url:None)}
                @contextlib.contextmanager
                def claimed(*args, **kwargs): yield lambda:None
                argv=['extend_parity.py','--report',str(source),'--out',str(root/'out'),
                      '--root',str(root),'--toolchain',str(root),'--repo',str(root)]
                with patch.object(sys,'argv',argv),patch('extend_parity.os.sched_setaffinity',create=True), \
                     patch('extend_parity.signal.signal'),patch('extend_parity.claim',claimed), \
                     patch('extend_parity.wait_for_load'),patch('extend_parity.load_module',side_effect=lambda n,p:modules[n]):
                    self.assertEqual(extend_parity.main(),1)
                result=json.loads((root/'out/gate.json').read_text())
                self.assertEqual(result['checks']['model/tokens-logprobs']['status'],'PASS')
                self.assertEqual(result['checks']['cpu']['status'],'FAIL')
                self.assertEqual(source.read_bytes(),original)
                self.assertEqual(len(result['parity_extension']['raw_sha256']),8)
        finally: scratch.rmdir()

    def test_http_distributions_and_hard_errors(self):
        def record(value,ok=True): return [dict(name='generation',ok=ok,result=dict(output_ids=[value],logprob=float(value)))]
        up=[record(0),record(1)]
        same=[record(i) for i in (0,1,2,3)]
        self.assertTrue(traffic_stats.compare(up,same,same,lambda x:x)[0])
        stable=[record(0)]*4; changed=[record(10)]*4
        self.assertFalse(traffic_stats.compare([record(0)]*2,stable,changed,lambda x:x)[0])
        self.assertFalse(traffic_stats.compare(up,same,[record(0,False),*same[1:]],lambda x:x)[0])
        with self.assertRaises(ValueError): traffic_stats.compare(up,same,same[:3],lambda x:x)
        with self.assertRaises(ValueError): traffic_stats.compare(up,same,[[],*same[1:]],lambda x:x)
        self.assertTrue(traffic_stats.compare([record(0)]*2,stable,changed,lambda x:x,['generation'])[0])
        self.assertFalse(traffic_stats.compare(up,same,[record(0,False),*same[1:]],lambda x:x,['generation'])[0])

    def test_repetition_compatibility(self):
        r=dict(complete=True,host='host',cpu_affinity='0-15',upstream_revision='pin',
               trees={side:dict(revision='sha',binary_sha256='hash') for side in ('base','candidate')},
               profiles={'model':dict(model='checkpoint',tp=2,gpus=[0,1],common=[],native=[],upstream=[])})
        combine_repetitions.compatible([r,copy.deepcopy(r)])
        for change in (dict(complete=False),dict(host='other'),dict(cpu_affinity='16-31'),dict(upstream_revision='other'),dict(cell_extension={})):
            with self.assertRaises(ValueError): combine_repetitions.compatible([r,dict(r,**change)])
        changed=copy.deepcopy(r); changed['trees']['candidate']['binary_sha256']='other'
        with self.assertRaises(ValueError): combine_repetitions.compatible([r,changed])
        changed=copy.deepcopy(r); changed['profiles']['model']['gpus']=[2,3]
        with self.assertRaises(ValueError): combine_repetitions.compatible([r,changed])

    def test_pooling_keeps_the_bad_window(self):
        scratch=Path(tempfile.mkdtemp(prefix='gate-test-', dir=Path(__file__).parent))
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                roots=[Path(directory)/str(i) for i in range(2)]
                for window,root in enumerate(roots):
                    for i,side in enumerate(('base','candidate','candidate','base')):
                        run=root/f'{i}-{side}'; run.mkdir(parents=True)
                        rate=80. if window==0 and side=='candidate' else 100.
                        record=dict(workload={'test':1},prompt_sha256=['same'],
                            metrics={'median_decode_tokens_per_second':rate},
                            runs=[dict(wall_seconds=1/rate,requests=[dict(output_ids=[1])]) for _ in range(50)])
                        for cell in ('C1','C8','prefill4K'): (run/(cell+'.json')).write_text(json.dumps(record))
                with patch('gate.tail_spreads',return_value={}):
                    result,_=performance_from_raw(roots[0],None,[roots[1]])
                value=result['C1.median_decode_tokens_per_second']
                self.assertEqual(value['candidate'],[80.,80.,100.,100.])
                self.assertEqual(value['ratio'],.9)
                self.assertFalse(value['passed'])
                for path in roots[1].glob('*/*.json'):
                    if path.name!='C8.json': path.unlink()
                with patch('gate.tail_spreads',return_value={}):
                    scoped,_=performance_from_raw(roots[0],None,[roots[1]],cells=['C8'])
                self.assertEqual(scoped['C8.median_decode_tokens_per_second']['ratio'],.9)
                self.assertFalse(any(k.startswith('C1.') for k in scoped))
        finally: scratch.rmdir()

    def test_cell_repeat_refuses_unfinished_source(self):
        scratch=Path(tempfile.mkdtemp(prefix='gate-test-', dir=Path(__file__).parent))
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                root=Path(directory); source=root/'source.json';source.write_text('{"complete": false}')
                argv=['repeat_cell.py','--report',str(source),'--out',str(root/'out'),'--cell','C8']
                with patch.object(sys,'argv',argv),patch('repeat_cell.claim') as claim:
                    with self.assertRaisesRegex(ValueError,'complete run'): repeat_cell.main()
                    claim.assert_not_called()
                self.assertFalse((root/'out').exists())
        finally: scratch.rmdir()

    @patch.object(Gate, "reference_identity", lambda self: {"test": "isolated-environment"})
    def test_builds_and_cpu_do_not_hold_gpu_claim(self):
        events=[]; root=Path(__file__).resolve().parents[2]
        g=Gate.__new__(Gate)
        g.a=SimpleNamespace(models='model',tp=None,gpus=[0,1],kernel_trace=False,
            base='base',candidate='candidate',repo=root,upstream_source=root,
            upstream_venv=root,claims=root/'unused',owner='test')
        g.profiles={'model':dict(model=str(root),tp=[1,2])}
        g.checks={};g.report={'status':'PASS'}
        g.save=lambda:None;g.check=lambda *args,**kwargs:None
        def prepare(side,ref): events.append('build/'+side);return root
        def cpu(side,tree): events.append('cpu/'+side);return {'test':'passed'}
        g.prepare=prepare;g.cpu=cpu
        g.model=lambda name,profile,tp,trees:events.append('model/'+str(tp))
        @contextlib.contextmanager
        def claimed(*args, **kwargs):
            events.append('claim')
            try: yield lambda:None
            finally: events.append('release')
        import gate
        with patch('gate.claim',claimed),patch('gate.capture',return_value=gate.PIN), \
             patch('gate.load_module',return_value=SimpleNamespace(counts=lambda registries:{})):
            self.assertEqual(g.run(),0)
        self.assertEqual(events,['build/base','build/candidate','cpu/base','cpu/candidate',
            'claim','model/1','release','claim','model/2','release'])
        def fail(*args): raise RuntimeError('model failed')
        g.model=fail
        with patch('gate.claim',claimed),patch('gate.capture',return_value=gate.PIN), \
             patch('gate.load_module',return_value=SimpleNamespace(counts=lambda registries:{})):
            with self.assertRaisesRegex(RuntimeError,'model failed'): g.run()
        self.assertEqual(events[-2:],['claim','release'])

    def test_parallel_placement_isolation(self):
        hosts = {'a': {'host': 'host-a'}, 'b': {'host': 'host-b'}}
        first = dict(model='qwen3_5', tp=1, host='a', gpus=[0], cpus='64-79', port=31000)
        second = dict(model='qwen3_5', tp=2, host='a', gpus=[1,2], cpus='80-95', port=31010)
        parallel.validate([first, second], hosts)
        for update in ({'gpus':[0,1]}, {'cpus':'79-95'}, {'port':31001}):
            with self.assertRaisesRegex(ValueError,'overlapping'):
                parallel.validate([first, dict(second, **update)], hosts)
        parallel.validate([first, dict(second, host='b', gpus=[0,1], cpus='64-79', port=31000)], hosts)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            parallel.validate([first, first], hosts)
        with self.assertRaisesRegex(ValueError,'distinct'):
            parallel.validate([dict(second,gpus=[1,1])], hosts)
        with self.assertRaisesRegex(ValueError,'empty'):
            parallel.validate([], hosts)

    def test_parallel_remote_failure_and_report(self):
        row = dict(model='qwen3_5', tp=1, host='a', gpus=[0], cpus='64-79', port=31000)
        args = SimpleNamespace(base='sha',candidate='sha',out=Path('/allowed/result'),kernel_trace=False,quick=True)
        hosts = {'a': {'host':'host-a'}}
        for exit_status, report, expected in [('0',{'status':'PASS','complete':True},'PASS'),
                ('1',{'status':'PASS','complete':True},'FAIL'),
                ('0',{'status':'PASS'},'FAIL'),('lost',None,'FAIL')]:
            responses = ['/home/user','','','123','','',exit_status,
                         json.dumps(report) if report else '']
            with patch('parallel.ssh',side_effect=responses) as ssh, patch('parallel.time.sleep'), patch.object(Path,'write_text'):
                name, result = parallel.run(row,hosts,args)
            self.assertEqual(result['status'],expected)
            self.assertEqual(name,'qwen3_5-tp1')
            self.assertIn('mkdir',ssh.call_args_list[2].args[1])
            self.assertTrue(ssh.call_args_list[3].args[1].startswith('setsid nohup'))
            self.assertIn('--quick',ssh.call_args_list[3].args[1])
            self.assertIn('--port 31000',ssh.call_args_list[3].args[1])
        with patch('parallel.ssh',side_effect=['/home/user','',RuntimeError('existing job')]):
            with self.assertRaisesRegex(RuntimeError,'existing job'):
                parallel.run(row,hosts,args)

    def test_parallel_revisions_must_match(self):
        a = dict(revisions=dict(base='a',candidate='b'))
        self.assertEqual(parallel.revision_consistency({'one':a,'two':a})['status'],'PASS')
        for b in ({}, dict(revisions=dict(base='a',candidate='c'))):
            self.assertEqual(parallel.revision_consistency({'one':a,'two':b})['status'],'FAIL')
        self.assertEqual(parallel.revision_consistency({})['status'],'FAIL')

    def test_failed_build_never_claims_gpus(self):
        events = []
        @contextlib.contextmanager
        def claimed(*args, **kwargs):
            events.append('claim')
            try: yield
            finally: events.append('release')
        g = Gate.__new__(Gate)
        g.a = SimpleNamespace(models='qwen3_5',tp=1,gpus=[0],kernel_trace=False,
                              claims=Path('claims'),owner='test',base='base',candidate='candidate')
        g.profiles = {'qwen3_5':dict(model=str(Path(__file__).parent),tp=[1])}
        g.checks = {}; g.report = {}; g.save = lambda: None
        def prepare(*args):
            events.append('build')
            raise RuntimeError('build failed')
        g.prepare = prepare
        with patch('gate.claim',claimed):
            with self.assertRaisesRegex(RuntimeError,'build failed'): g.run()
        self.assertEqual(events,['build'])

    def test_peak_memory_uses_maxima_and_metric_noise_rule(self):
        self.assertTrue(performance_verdict([67524,67544],[67514,67476],peak=True)['passed'])
        self.assertFalse(performance_verdict([100,120],[100,100],peak=True)['passed'])
        self.assertTrue(performance_verdict([100,126],[100,120],peak=True)['passed'])

    def test_tail_spread_uses_base_rounds_and_keeps_real_regressions(self):
        root=Path(__file__).resolve().parents[2]
        http=load_module('http_stats',root/'tools/benchmark/benchmark_gate_http.py')
        def record(values):
            return {'runs':[{'requests':[dict(ttft_seconds=v,e2e_seconds=v,intervals_seconds=[v,v]) for _ in range(8)]} for v in values]}
        stable=record([1.]*7)
        noisy=record([1.]*6+[1.2])
        spread=tail_spreads([noisy,noisy],http.quantiles,resamples=200)['ttft.p99']['spread']
        self.assertGreater(spread,0.19)
        self.assertTrue(performance_verdict([1.1,1.1],[1.,1.],noise_spread=spread)['passed'])
        self.assertFalse(performance_verdict([1.5,1.5],[1.,1.],noise_spread=spread)['passed'])
        self.assertEqual(tail_spreads([stable,stable],http.quantiles,resamples=100)['ttft.p99']['spread'],0.)
        with self.assertRaises(ValueError): tail_spreads([stable],http.quantiles)
        with self.assertRaises(ValueError): performance_verdict([1],[1],noise_spread=float('nan'))

    def test_recheck_never_clears_incomplete_or_correctness_failure(self):
        scratch=Path(tempfile.mkdtemp(prefix='gate-test-', dir=Path(__file__).parent))
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                root=Path(directory); source=root/'prior.json'
                for index,(complete,correct,status) in enumerate([(False,'PASS',1),(True,'FAIL',1),(True,'PASS',0)]):
                    report=dict(complete=complete,raw_root=str(root),profiles={'model':{}},checks={
                        'model/tokens-logprobs':dict(status=correct),
                        'model/performance':dict(status='FAIL'),
                        'model/peak-memory':dict(status='FAIL',rank_peaks_mib={'0':[100,100,100,100]})})
                    source.write_text(json.dumps(report)); before=source.read_bytes()
                    argv=['recheck.py','--report',str(source),'--out',str(root/str(index)),
                          '--repo',str(Path(__file__).resolve().parents[2])]
                    with patch.object(sys,'argv',argv), patch('recheck.performance_from_raw',return_value=({'lat':dict(passed=True,ratio=1.)},{})):
                        self.assertEqual(recheck.main(),status)
                    self.assertEqual(source.read_bytes(),before)
                    result=json.loads((root/str(index)/'gate.json').read_text())
                    self.assertEqual(result['checks']['model/tokens-logprobs']['status'],correct)
        finally: scratch.rmdir()

    def test_profile_startup_environment_is_scoped(self):
        scratch=Path(tempfile.mkdtemp(prefix='gate-test-', dir=Path(__file__).parent))
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                g=Gate.__new__(Gate); g.env={'PATH':'/bin'}
                g.a=SimpleNamespace(root=Path(directory),toolchain=Path('/toolchain'))
                profiles=json.loads(Path(__file__).with_name('profiles.json').read_text())
                qwen=g.environment(Path(directory),[0,1],profiles['qwen4_exp'])
                self.assertEqual(qwen['QVAC_GRID_STARTUP_TIMEOUT_MS'],'3600000')
                self.assertEqual(qwen['CUDA_VISIBLE_DEVICES'],'0,1')
                self.assertNotIn('QVAC_GRID_STARTUP_TIMEOUT_MS',g.environment(Path(directory),[2],profiles['qwen3_5']))
        finally: scratch.rmdir()

    def test_performance_noise_and_regression(self):
        self.assertTrue(performance_verdict([126,128],[100,130])['passed'])
        self.assertTrue(performance_verdict([104,104],[100,100])['passed'])
        self.assertFalse(performance_verdict([110,110],[100,101])['passed'])
        self.assertFalse(performance_verdict([90,90],[100,101],True)['passed'])
        self.assertTrue(performance_verdict([90,90],[85,110],True)['passed'])
        self.assertEqual(performance_verdict([1,1,100],[1,1,1],True)['ratio'],1)

    def test_load_wait(self):
        # Servers own their per-GPU cores and builds run SCHED_IDLE on the other half,
        # so the server-core sample is recorded but never blocks the gate.
        with patch('gate.cpu_busy',return_value=1.0), patch('gate.os.getloadavg',return_value=(200,0,0)), patch('gate.time.sleep') as sleep, patch('gate.write') as write:
            wait_for_load(Path('unused'))
            sleep.assert_not_called()
            self.assertEqual(write.call_args[0][1][0]['busy_fraction'], 1.0)

    def test_performance_measurements_fail_closed(self):
        self.assertEqual(measured_ratio([2., 4.], [1., 2.]), 2.)
        for values in ([], [float('nan')], [float('inf')], [0.], [-1.]):
            with self.assertRaises(ValueError): measured_ratio(values, [1.])
            with self.assertRaises(ValueError): measured_ratio([1.], values)

    def test_traffic_coverage_fail_closed(self):
        rows = [{'name': 'generation'}, {'name': 'errors'}]
        refs, _ = traffic_cases(rows, rows)
        for upstream, native, expected in ((rows, rows[:1], None), (rows+rows, rows, None),
                (rows, rows+rows, None), ([], [], None), (rows[:1], rows[:1], refs.keys())):
            with self.assertRaises(ValueError): traffic_cases(upstream, native, expected)

    def test_rank_memory_excludes_unselected_gpus(self):
        root=Path(__file__).resolve().parents[2]
        spec=importlib.util.spec_from_file_location('benchmark_gate', root/'tools/benchmark/benchmark_gate.py')
        benchmark=importlib.util.module_from_spec(spec); spec.loader.exec_module(benchmark)
        sampler=benchmark.MemorySampler([4,5],compute_processes=True)
        queries=['4, gpu4\n5, gpu5\n',
                 '101, gpu4, 123\n102, gpu5, 456\n201, gpu6, 900\n103, gpu4, 10\n']
        with patch.object(benchmark.subprocess,'check_output',side_effect=queries):
            self.assertEqual(sampler._process_memory(),{'4':133,'5':456})
        self.assertFalse(benchmark.MemorySampler([4]).compute_processes)

    def test_benchmark_argument_order(self):
        # Exercise the actual call's argv against the reused tool's parser.
        root=Path(__file__).resolve().parents[2]
        spec=importlib.util.spec_from_file_location('benchmark_gate', root/'tools/benchmark/benchmark_gate.py')
        benchmark=importlib.util.module_from_spec(spec); spec.loader.exec_module(benchmark)
        source=ast.parse((Path(__file__).parent/'gate.py').read_text())
        argv=next(n for n in ast.walk(source) if isinstance(n,ast.List)
                  and any(isinstance(x,ast.Constant) and x.value=='--prompt-tokens' for x in n.elts))
        scope=dict(sys=sys,side='base',tools=root/'tools',url='http://localhost:1',corpus=Path('tokens.json'),
                   math=__import__("math"),length=512,concurrency=8,gpus=[4],target=Path('result.json'),
                   self=SimpleNamespace(a=SimpleNamespace(repeats=17)))
        for concurrency, repeats, expected in ((8,17,17),(8,1,7),(1,1,50)):
            scope['concurrency']=concurrency
            scope['self'].a.repeats=repeats
            value=eval(compile(ast.Expression(argv),'<benchmark argv>','eval'),scope)
            with patch.object(sys,'argv',list(map(str,value[1:]))):
                args=benchmark.parse_args()
            self.assertTrue(args.http)
            self.assertEqual(args.concurrency,concurrency)
            self.assertEqual(args.repeats,expected)
            self.assertEqual(args.backend,'native')
            self.assertEqual(args.command,[])
            scope['side']='upstream'
            value=eval(compile(ast.Expression(argv),'<upstream benchmark argv>','eval'),scope)
            with patch.object(sys,'argv',list(map(str,value[1:]))):
                self.assertEqual(benchmark.parse_args().backend,'upstream')
            scope['side']='base'

    def test_kernel_sequence_includes_eager_and_multiple_graphs(self):
        with contextlib.closing(sqlite3.connect(':memory:')) as db:
            db.execute('CREATE TABLE StringIds(id INTEGER,value TEXT)')
            db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId INTEGER, start INTEGER, correlationId INTEGER, demangledName INTEGER, graphId INTEGER)')
            db.executemany('INSERT INTO StringIds VALUES (?,?)',[(1,'prefill'),(2,'decode'),(3,'sample')])
            db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?)',
                           [(0,10,1,1,10),(0,20,2,2,20),(0,30,3,3,0),(1,10,1,2,20)])
            with patch('trace.sqlite3.connect',return_value=db):
                self.assertEqual(kernel_trace.kernel_sequence('unused'),
                                 {'0':['prefill','decode','sample'],'1':['decode']})
                db.execute('DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL')
                with self.assertRaisesRegex(RuntimeError,'empty kernel trace'):
                    kernel_trace.kernel_sequence('unused')

    def test_traffic_seed_is_injected_once(self):
        source=ast.parse((Path(__file__).parent/'gate.py').read_text())
        common=next(n.value for n in ast.walk(source) if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=='common' for t in n.targets))
        profiles=json.loads((Path(__file__).parent/'profiles.json').read_text())
        parser=argparse.ArgumentParser()
        parser.add_argument('--native-arg',action='append'); parser.add_argument('--upstream-arg',action='append')
        for profile in profiles.values():
            values=eval(compile(ast.Expression(common),'<traffic common>','eval'),dict(tp=profile['tp'][0],profile=profile))
            args=parser.parse_args(traffic_extra_args(values,profile))
            self.assertEqual(['--random-seed','1234',*args.native_arg].count('--random-seed'),1)
            self.assertEqual(args.upstream_arg.count('--random-seed'),1)

    def test_cpu(self):
        self.assertEqual(cpu_regressions({'ok':'passed','old':'failed','gone':'passed'},
                                        {'ok':'skipped','old':'failed'}), ['gone','ok'])
        self.assertEqual(cpu_regressions({'skip':'skipped','old':'failed'},
                                        {'skip':'failed','new':'failed','old':'failed'}), ['new','skip'])
    def fixture(self):
        return {c:[{'output_ids':[1,2], 'output_token_logprobs':[[0.0,1],[-1.0,2]], 'output_top_logprobs':[[[0.0,1]],[[-1.0,2]]]} for _ in range(10)] for c in ('1','8')}
    def test_identity(self):
        a=self.fixture()
        self.assertTrue(parity(a,a,[a,a],False)[0])
    def test_logprob_and_tokens(self):
        a=self.fixture(); b=copy.deepcopy(a); b['8'][9]['output_token_logprobs'][0][0]=.00001
        self.assertFalse(parity(a,a,[b,a],False)[0])
        self.assertFalse(parity(a,a,[b,a],False)[1]['C8/9/output_token_logprobs']['passed'])
        b=copy.deepcopy(a); b['1'][9]['output_token_logprobs'][0][0]=.00001
        self.assertFalse(parity(a,a,[b,a],False)[0])
        self.assertTrue(parity(a,a,[b,a],True,lp_tol=.05)[0])
        b=copy.deepcopy(a); b['1'][0]['output_ids'][0]=3
        self.assertFalse(parity(a,a,[b,a],True)[0])
    def test_stable_c8_fields_block_the_aggregate(self):
        from gate import parity_references
        refs = [self.fixture() for _ in range(3)]
        for field in ('output_ids', 'output_token_logprobs', 'output_top_logprobs'):
            candidate = copy.deepcopy(refs[0])
            candidate['8'][7][field] = ([16779, 2] if field == 'output_ids' else
                [[-1., 1], [-1., 2]] if field == 'output_token_logprobs' else
                [[[-1., 1]], [[-1., 2]]])
            passed, fields = parity_references(refs, [candidate], True, .05)
            self.assertFalse(passed, field)
            self.assertFalse(fields['C8/7/'+field]['informative'])
        # Noise in one field does not waive stable fields or other prompts.
        refs[1]['8'][7]['output_top_logprobs'][0][0][0] = -.1
        candidate = copy.deepcopy(refs[0])
        candidate['8'][7]['output_top_logprobs'][0][0][0] = -1.
        passed, fields = parity_references(refs, [candidate], True, .05)
        self.assertTrue(passed)
        self.assertTrue(fields['C8/7/output_top_logprobs']['informative'])
        candidate['8'][7]['output_ids'][0] = 16779
        self.assertFalse(parity_references(refs, [candidate], True, .05)[0])
        candidate = copy.deepcopy(refs[0]); candidate['8'][6]['output_ids'][0] = 16779
        self.assertFalse(parity_references(refs, [candidate], True, .05)[0])

    def test_c8_replay_checks_composition_and_keeps_async_diagnostic(self):
        from gate import parity_references
        a = self.fixture()
        a['c8_partitions'] = [list(range(8)), [8, 9]]
        a['8_async'] = copy.deepcopy(a['8'])
        b = copy.deepcopy(a)
        b['8_async'][7]['output_ids'][0] = 16779
        passed, fields = parity_references([a, a, a], [b], True, .05)
        self.assertTrue(passed)
        self.assertFalse(fields['C8-async/7/output_ids']['passed'])
        self.assertTrue(fields['C8-async/7/output_ids']['informative'])
        b['8'][7]['output_ids'][0] = 16779
        self.assertFalse(parity_references([a, a, a], [b], True, .05)[0])
        for partitions in (None, [[0], list(range(1, 8)), [8, 9]]):
            b = copy.deepcopy(a)
            if partitions is None:
                del b['c8_partitions']
            else:
                b['c8_partitions'] = partitions
            with self.assertRaisesRegex(ValueError, 'partitions'):
                parity_references([a, a], [b], True, .05)

    def test_probe_replays_ordered_c8_with_independent_warmups(self):
        prompts = [[i] for i in range(10)]
        batches = []
        def request(url, ids, outputs=64, *, batch=False, acceptance=None):
            if batch:
                batches.append(ids)
                return [{'output_ids': row} for row in ids]
            return {'output_ids': ids}
        with patch('probe.request', side_effect=request), patch('probe.concurrent.futures.ThreadPoolExecutor') as pool:
            pool.return_value.__enter__.return_value.map.side_effect = lambda fn, rows: map(fn, rows)
            flush = Mock()
            result = probe.run('http://localhost', prompts, flush)
        self.assertEqual(batches, [prompts[:8], prompts[8:]])
        self.assertEqual(flush.call_count, 4)
        self.assertEqual(result['c8_partitions'], [list(range(8)), [8, 9]])
        self.assertEqual(result['8'], result['8_async'])

    def test_batch_probe_rejects_partial_and_malformed_responses(self):
        row = dict(output_ids=[1, 2], meta_info=dict(
            output_token_logprobs=[[0., 1], [-1., 2]],
            output_top_logprobs=[[[0., 1]], [[-1., 2]]]))
        for response in (row, [row], [row, dict(output_ids=[1, 2])]):
            with patch('probe.urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())):
                with self.assertRaises(ValueError):
                    probe.request('http://localhost', [[1], [2]], outputs=2, batch=True)
        with patch('probe.urllib.request.urlopen', return_value=io.BytesIO(json.dumps([row, row]).encode())):
            self.assertEqual(len(probe.request('http://localhost', [[1], [2]], outputs=2, batch=True)), 2)
    def test_spread_is_per_prompt(self):
        a=self.fixture(); b=copy.deepcopy(a); b['1'][0]['output_token_logprobs'][0][0]=.1
        c=copy.deepcopy(a); c['1'][0]['output_token_logprobs'][0][0]=.05
        self.assertTrue(parity(a,b,[c,c],True)[0])
        c['1'][1]['output_token_logprobs'][0][0]=.01
        self.assertFalse(parity(a,b,[c,c],True)[0])
    def test_incomplete_top_logprobs(self):
        response=dict(output_ids=[1,2],meta_info=dict(
            output_token_logprobs=[[0.0,1],[-1.0,2]],output_top_logprobs=[[[0.0,1]]]))
        with patch('probe.urllib.request.urlopen',return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaisesRegex(ValueError,'incomplete generation'):
                probe.request('http://localhost', [1], outputs=2)

    def test_missing_field(self):
        a=self.fixture()
        del a['1'][0]['output_top_logprobs']
        with self.assertRaisesRegex(ValueError,'parity fields'):
            parity(a,a,[a,a],False)

    def test_nonfinite(self):
        with self.assertRaises(ValueError): distance(float('nan'),0.)
    def test_claim_release_and_reservation(self):
        scratch=Path(tempfile.mkdtemp(prefix='gate-test-', dir=Path(__file__).parent))
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                path=Path(directory)/'claims.txt'
                other='2026-10-31 other h100-node-a GPUs 0,1 work\n'
                path.write_text(other)
                with patch('gate.idle_gpus',return_value={4: True, 5: True}):
                    with self.assertRaisesRegex(RuntimeError,'body'):
                        with claim(path,[4,5],'codex-gate',timeout=0):
                            self.assertIn('codex-gate',path.read_text())
                            raise RuntimeError('body')
                    self.assertEqual(path.read_text(),other)
                    path.write_text(other+'RESERVED h100-node-a GPUs 4-5 work\n')
                    with self.assertRaisesRegex(RuntimeError,'claimed'):
                        with claim(path,[4,5],'codex-gate',timeout=0): pass
                path.write_text(other)
                with patch('gate.idle_gpus',return_value={4: False, 5: True}):
                    with self.assertRaisesRegex(RuntimeError,'idle'):
                        with claim(path,[4,5],'codex-gate',timeout=0): pass
                self.assertEqual(path.read_text(),other)
                with patch('gate.idle_gpus',return_value={4: True, 5: True}):
                    with claim(path,[4,5],'codex-gate',timeout=0) as verify:
                        verify()
                        path.write_text(path.read_text()+'2026-10-31 late GPUs 4,5 work\n')
                        with self.assertRaisesRegex(RuntimeError,'claimed'): verify()
                    self.assertNotIn('codex-gate',path.read_text())
                    self.assertIn('late GPUs 4,5',path.read_text())
        finally: scratch.rmdir()

    def test_incomplete(self):
        a=self.fixture(); b=copy.deepcopy(a); b['8'].pop()
        with self.assertRaises(ValueError): parity(a,a,[a,b],False)

if __name__=='__main__': unittest.main()
