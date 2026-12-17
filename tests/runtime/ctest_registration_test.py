#!/usr/bin/env python3
"""Exercise real CTest registration: differential EXE must be the interpreter."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    cmake, ctest = shutil.which('cmake'), shutil.which('ctest')
    if not cmake or not ctest:
        print('QVAC_GRID_TEST_SKIPPED: CMake and CTest are required')
        return
    registration = Path(__file__).resolve().parents[1] / 'ctest_registration.cmake'
    with tempfile.TemporaryDirectory(prefix='qvac-ctest-registration-') as tmp:
        root = Path(tmp)
        source = '''cmake_minimum_required(VERSION 3.20)
project(registration NONE)
enable_testing()
add_executable(qvac_grid_http_chat_serialization_smoke IMPORTED)
set_target_properties(qvac_grid_http_chat_serialization_smoke PROPERTIES IMPORTED_LOCATION "${CMAKE_COMMAND}")
add_executable(qvac_grid_kv_cache_configurator_smoke IMPORTED)
set_target_properties(qvac_grid_kv_cache_configurator_smoke PROPERTIES IMPORTED_LOCATION "${CMAKE_COMMAND}")
include("%s")
''' % registration.as_posix()
        # The SM10x component registrations must coexist with the GLM verify
        # registrations.
        components = (
            'qvac_grid_nvfp4_cute_linear_replay', 'qvac_grid_nvfp4_quantizer_replay',
            'qvac_grid_bf16_gemm_replay', 'qvac_grid_hc_prenorm_replay', 'qvac_grid_mqa_logits_replay',
            'qvac_grid_nvfp4_trtllm_moe_replay', 'qvac_grid_nvfp4_trtllm_bypassed_moe_replay',
            'qvac_grid_trtllm_sparse_mla_replay',
            'qvac_grid_dsa_trtllm_replay', 'qvac_grid_dsa_trtllm_dense_replay',
            'qvac_grid_flashinfer_kda_prefill_replay', 'qvac_grid_kda_verify_replay',
            'qvac_grid_glm5_next_kda_verify_layer_replay',
        )
        declarations = ''.join(
            'add_executable(%s IMPORTED)\n'
            'set_target_properties(%s PROPERTIES IMPORTED_LOCATION "${CMAKE_COMMAND}")\n'
            % (target, target) for target in components)
        source = source.replace('include(', declarations + 'include(', 1)
        (root / 'CMakeLists.txt').write_text(source)
        cmd = [cmake, '-S', str(root), '-B', str(root / 'build'),
               '-DPython3_EXECUTABLE=' + sys.executable]
        configured = subprocess.run(cmd, capture_output=True, text=True)
        assert configured.returncode == 0, configured.stdout + configured.stderr
        listing = json.loads(subprocess.check_output(
            [ctest, '--test-dir', str(root / 'build'), '--show-only=json-v1'], text=True))
        assert set(components) <= {t['name'] for t in listing['tests']}, listing
        test = next(t for t in listing['tests']
                    if t['name'] == 'qvac_grid_http_chat_serialization_differential')
        exe = next(a.split('=', 1)[1] for a in test['command']
                   if a.startswith('-DQVAC_GRID_TEST_EXE='))
        assert os.path.samefile(exe, sys.executable), test
        assert any('http_chat_serialization_differential.py' in a for a in test['command'])
        (root / 'CMakeLists.txt').write_text(source + '\nqvac_grid_ctest(qvac_grid_http_chat_serialization_smoke EXE "")\n')
        failed = subprocess.run(cmd, capture_output=True, text=True)
        assert failed.returncode != 0, 'explicit empty EXE was silently accepted'
        assert 'EXE requires a non-empty program' in failed.stderr, failed.stderr
    print('CTest interpreter selection and empty-EXE rejection passed')


if __name__ == '__main__':
    main()
