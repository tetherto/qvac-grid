#!/usr/bin/env python3
"""Run the same ordered, audited CTest stages locally and from CI."""
from __future__ import annotations
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    'fast': ('ci-cpu', 'ci_fast', [
        'environment_policy', 'shared_code_policy', 'qualification_campaign_tool',
        'correctness_matrix', 'serving_evidence_tool', 'campaign_adapter',
        'tilelang_compile_server', 'sidecar_cache_lock', 'benchmark_gate_http_tool',
        'build_package_tool', 'package_templates', 'autotune_package', 'target_kernel_profile',
        'ci_runner', 'stage_reference_data', 'kernel_bundle', 'stage_packages_test',
        'test_input_skip']),
    'cpu': ('ci-cpu', 'ci_cpu', [
        'http_socket_smoke', 'http_event_signal_smoke', 'http_intake_smoke',
        'parallel_config_smoke', 'worker_exit_status_smoke', 'qsa_decode_schedule_smoke',
        'server_environment_smoke', 'decode_graph_schedule_smoke',
        'deepseek_v41_hc_projection_policy', 'deepseek_v41_hc_projection_policy_tp8']),
    'safety': ('ci-safety', 'ci_safety', ['http_safety', 'json_safety', 'stream_safety']),
    'fuzz': ('ci-safety', 'ci_fuzz', [f'fuzz_{area}_{mode}'
        for area in ('http', 'json', 'stream') for mode in ('corpus', 'smoke')]),
}


def check_inventory(inventory, expected):
    tests = inventory.get('tests', [])
    actual = [t['name'] for t in tests]
    expected = set(expected)
    if not actual or len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError(f'test inventory mismatch: missing={sorted(expected-set(actual))}, '
                         f'unexpected={sorted(set(actual)-expected)}; selected={len(actual)}')
    for test in tests:
        properties = {p['name']: p.get('value') for p in test.get('properties', [])}
        if properties.get('DISABLED'):
            raise ValueError(f'disabled required test: {test["name"]}')
    return actual


def check_results(path, expected):
    root = ET.parse(path).getroot()
    cases = list(root.iter('testcase'))
    actual = [case.get('name') for case in cases]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError('JUnit results do not match the selected test inventory')
    bad = [case.get('name') for case in cases
           if any(case.find(tag) is not None for tag in ('skipped', 'failure', 'error'))
           or case.get('status') not in (None, 'run')]
    if bad:
        raise ValueError(f'required tests did not pass: {bad}')
    return len(cases)


def command(argv, log, env):
    # Keep complete command/output evidence even when a stage fails.
    with log.open('w') as output:
        output.write(json.dumps(argv) + '\n')
        output.flush()
        result = subprocess.run(argv, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'command exited {result.returncode}; see {log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', action='append', choices=STAGES,
                        help='Select stages; execution always follows fast,cpu,safety,fuzz order')
    parser.add_argument('--output', type=Path, help='New evidence directory; must not exist')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--fuzz-seconds', type=int, default=10)
    args = parser.parse_args()
    if args.jobs < 1 or args.fuzz_seconds < 1:
        parser.error('jobs and fuzz-seconds must be positive')
    selected = set(args.stage or STAGES)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output = (args.output or ROOT / 'build-ci-results' / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    scratch_context = tempfile.TemporaryDirectory(prefix='qg-')
    scratch = Path(scratch_context.name)
    env['TMPDIR'] = str(scratch)
    # Do not silently suppress diagnostics through inherited local settings.
    env['ASAN_OPTIONS'] = 'detect_leaks=1:halt_on_error=1'
    env['UBSAN_OPTIONS'] = 'halt_on_error=1:print_stacktrace=1'
    summary = dict(status='running', stages=[], deferred=[
        'full CPU/reference suite (requires pinned inference dependencies and fixtures)',
        'SM90/SM120 component and bounded TP1 serving (requires matching build/packages)',
        'multi-GPU, SM90/SM103 and full performance qualification'])
    configured = set()
    try:
        summary['revision'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        summary['worktree_status'] = subprocess.check_output(
            ['git', 'status', '--short'], cwd=ROOT, text=True)
        (output/'changes.patch').write_bytes(subprocess.check_output(
            ['git', 'diff', '--binary', 'HEAD'], cwd=ROOT))
        # Include new harness sources in evidence before they are committed.
        untracked = subprocess.check_output(
            ['git', 'ls-files', '--others', '--exclude-standard', '-z'], cwd=ROOT).split(b'\0')
        for raw in filter(None, untracked):
            relative = Path(os.fsdecode(raw))
            source = ROOT/relative
            if source.is_file() and not source.is_symlink():
                destination = output/'untracked'/relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(source.read_bytes())
        for stage, (preset, label, names) in STAGES.items():
            if stage not in selected:
                continue
            folder = output / stage
            folder.mkdir()
            record = dict(name=stage, status='running', preset=preset)
            summary['stages'].append(record)
            print(f'{stage}: configuring/building {preset}; evidence {folder}', flush=True)
            if preset not in configured:
                configure = ['cmake', '--preset', preset]
                if preset == 'ci-safety':
                    configure.append(f'-DQVAC_GRID_FUZZ_SECONDS={args.fuzz_seconds}')
                command(configure, folder/'configure.log', env)
                command(['cmake', '--build', '--preset', preset, '--parallel', str(args.jobs)],
                        folder/'build.log', env)
                configured.add(preset)
            build = ROOT / ('build-ci-cpu' if preset == 'ci-cpu' else 'build-ci-safety')
            select = ['ctest', '--test-dir', str(build), '-L', f'^{label}$']
            result = subprocess.run(select + ['--show-only=json-v1'], cwd=ROOT, env=env,
                                    text=True, capture_output=True, check=True)
            (folder/'inventory.json').write_text(result.stdout)
            expected = ['qvac_grid_' + name for name in names]
            check_inventory(json.loads(result.stdout), expected)
            junit = folder/'results.xml'
            command(select + ['--no-tests=error', '--output-on-failure',
                    '--parallel', str(1 if stage == 'fuzz' else args.jobs),
                    '--output-junit', str(junit)], folder/'ctest.log', env)
            record.update(status='passed', tests=check_results(junit, expected))
            print(f'{stage}: passed {record["tests"]} tests', flush=True)
        summary['status'] = 'passed'
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, ET.ParseError) as error:
        summary.update(status='failed', error=str(error))
        if summary['stages']:
            summary['stages'][-1]['status'] = 'failed'
        print(f'FAILED: {error}', file=sys.stderr)
    finally:
        shutil.copytree(scratch, output/'scratch', symlinks=True)
        scratch_context.cleanup()
        (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(f'Evidence: {output}', flush=True)
    return 0 if summary['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
