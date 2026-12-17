#!/usr/bin/env python3
"""Audit a named test profile against an already configured inference build."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import shutil
import xml.etree.ElementTree as ET

from run import ROOT, check_inventory, check_results, command


def profile_parallelism(profile, cache, jobs):
    architecture = profile.get('cuda_arch')
    if architecture and f'QVAC_GRID_CUDA_ARCH:STRING={architecture}\n' not in cache:
        raise ValueError(f'profile requires a {architecture} build')
    return 1 if profile.get('serial') else jobs


def main():
    profiles = json.loads((Path(__file__).with_name('profiles.json')).read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, choices=profiles)
    parser.add_argument('--build-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='New evidence directory')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('jobs must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    scratch_context = tempfile.TemporaryDirectory(prefix='qg-')
    scratch = Path(scratch_context.name)
    env['TMPDIR'] = str(scratch)
    profile = profiles[args.profile]
    summary = dict(profile=args.profile, status='failed', description=profile['description'])
    try:
        missing = [name for name in profile['required_environment'] if not env.get(name)]
        if missing:
            raise ValueError(f'missing required inputs: {missing}')
        build = args.build_dir.resolve(strict=True)
        cache = (build/'CMakeCache.txt').read_text()
        if f'CMAKE_HOME_DIRECTORY:INTERNAL={ROOT}\n' not in cache:
            raise ValueError('build does not belong to this source checkout')
        jobs = profile_parallelism(profile, cache, args.jobs)
        summary['revision'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        summary['build_dir'] = str(build)
        summary['inputs'] = {name: env[name] for name in profile['required_environment']}
        expected = profile['tests']
        regex = '^('+'|'.join(re.escape(name) for name in expected)+')$'
        select = ['ctest', '--test-dir', str(build), '-R', regex]
        result = subprocess.run(select+['--show-only=json-v1'], capture_output=True, text=True,
                                env=env, check=True)
        (output/'inventory.json').write_text(result.stdout)
        check_inventory(json.loads(result.stdout), expected)
        junit = output/'results.xml'
        command(select+['--output-on-failure', '--no-tests=error', '--parallel',
                        str(jobs),
                        '--output-junit', str(junit)], output/'ctest.log', env)
        summary.update(status='passed', tests=check_results(junit, expected))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, ET.ParseError) as error:
        summary['error'] = str(error)
    shutil.copytree(scratch, output/'scratch', symlinks=True)
    scratch_context.cleanup()
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    return 0 if summary['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
