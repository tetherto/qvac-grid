"""Deterministic Qwen4Exp TP2/EP2 NEXTN serving against two target references."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools' / name) for name in
               ('refactor_gate', 'upstream_reference', 'benchmark')]
import benchmark_gate as benchmark
import gate
import probe
import traffic_parity as traffic
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('artifacts', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--port', type=int, default=34722)
    parser.add_argument('--side', choices=('all', 'reference', 'native'), default='all')
    args = parser.parse_args()
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    python = str(Path(venv, 'bin/python')) if venv else None
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    manifest = args.artifacts / 'sm90/qwen4_exp/manifest.json'
    if not (python and source and os.environ.get('TMPDIR') and
            args.server.is_file() and args.model.is_dir() and manifest.is_file()):
        print('QVAC_GRID_TEST_SKIPPED: upstream venv/source/model/artifacts/TMPDIR missing')
        return 77
    profile = json.loads(manifest.read_text())
    if profile.get('upstream_sglang_commit') != SGLANG_COMMIT:
        print('QVAC_GRID_TEST_SKIPPED: target Qwen4Exp package required')
        return 77
    if Path(sys.prefix) != Path(python).parent.parent:
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import sglang
    from transformers import AutoTokenizer
    upstream_hashes = {}
    for relative in ('srt/models/qwen4_exp.py', 'srt/models/qwen4_exp_mtp.py',
                     'srt/models/qwen3_5_mtp.py',
                     'kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py'):
        installed = Path(sglang.__file__).parent / relative
        expected = Path(source) / 'python/sglang' / relative
        digest = hashlib.sha256(installed.read_bytes()).hexdigest()
        assert hashlib.sha256(expected.read_bytes()).hexdigest() == digest, relative
        upstream_hashes[relative] = digest
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                              local_files_only=True)
    prompts = [tokenizer.encode(text) for text in probe.TEXTS]
    out = args.out or Path(tempfile.mkdtemp(prefix='target-qwen4-nextn-'))
    out.mkdir(parents=True, exist_ok=True)
    common = ['--tp-size', '2', '--ep-size', '2', '--attention-backend', 'fa3',
              '--mem-fraction-static', '.92', '--max-total-tokens', '49152',
              '--max-mamba-cache-size', '48', '--max-running-requests', '8',
              '--context-length', '32768', '--chunked-prefill-size', '8192',
              '--prefill-decode-interval', '0', '--enable-deterministic-inference',
              '--random-seed', '1234', '--trust-remote-code',
              '--cuda-graph-bs-decode', *map(str, range(1, 9)),
              '--cuda-graph-max-bs-decode', '8', '--speculative-algorithm', 'NEXTN',
              '--speculative-num-steps', '2', '--speculative-eagle-topk', '1',
              '--speculative-num-draft-tokens', '3']
    contract = dict(prompts=prompts, common=common, upstream_sha256=upstream_hashes,
                    model_config_sha256=hashlib.sha256(
                        (args.model / 'config.json').read_bytes()).hexdigest())
    contract_path = out / 'contract.json'
    if contract_path.exists():
        assert json.loads(contract_path.read_text()) == contract, 'reference contract changed'
    else:
        contract_path.write_text(json.dumps(contract, indent=2))
    url = f'http://127.0.0.1:{args.port}'
    sides = [('upstream', 0), ('upstream', 1)] if args.side != 'native' else []
    if args.side != 'reference':
        sides.append(('native', 0))
    for side, index in sides:
        raw = out / f'{side}-{index}'
        raw.mkdir(exist_ok=True)
        if (raw / 'parity.json').exists():
            raise RuntimeError(f'refusing to overwrite completed receipt: {raw}')
        env = dict(os.environ)
        if side == 'upstream':
            env.pop('CUDA_DISABLE_PTX_JIT', None)
            command = [str(ROOT / 'tools/upstream_reference/serve_upstream.sh'),
                       str(Path(python).parent.parent), str(args.model),
                       str(args.port), str(raw / 'upstream'), *common]
        else:
            env['CUDA_DISABLE_PTX_JIT'] = '1'
            env['QVAC_GRID_TARGET_VERIFY_CAPTURE_DIAGNOSTIC'] = '1'
            command = [str(args.server), '--model', str(args.model),
                       '--artifacts', str(args.artifacts), '--host', '127.0.0.1',
                       '--port', str(args.port), '--disable-model-defaults', *common]
        receipt = dict(argv=command, source=source,
                       environment={key: value for key, value in env.items()
                                    if key.startswith(('QVAC_GRID_', 'CUDA_', 'OMP_', 'TRITON_'))})
        (raw / 'command.json').write_text(json.dumps(receipt, indent=2))
        if traffic.healthy(url):
            raise RuntimeError('test port already occupied')
        server = traffic.start(command, raw / 'server.log', env)
        try:
            traffic.wait_healthy(server, url, raw / 'server.log', 1800)
            (raw / 'server-info.json').write_text(json.dumps(
                traffic.get_json(url + '/server_info'), indent=2))
            acceptance = []
            result = probe.run(url, prompts, benchmark.flush_upstream, acceptance)
            (raw / 'parity.json').write_text(json.dumps(result))
            (raw / 'acceptance.json').write_text(json.dumps(acceptance, indent=2))
            assert len(acceptance) == 30, 'missing speculative counters'
            assert all(row.get('spec_verify_ct', 0) > 0 for row in acceptance), \
                'request bypassed target verification'
            assert any(row.get('spec_accept_length', 0) > 1 for row in acceptance), \
                'no draft token accepted'
            if side == 'native':
                log = (raw / 'server.log').read_text()
                for batch in (1, 8):
                    assert f'cuda_graph_kind=target_verify capture_begin batch={batch}' in log, \
                        f'target-verify graph batch {batch} missing'
        finally:
            traffic.stop(server)
    if args.side == 'reference':
        return 0
    references = [json.loads((out / f'upstream-{i}/parity.json').read_text()) for i in range(2)]
    candidate = json.loads((out / 'native-0/parity.json').read_text())
    passed, fields = gate.parity_references(references, [candidate], False)
    required = [value for key, value in fields.items() if not key.startswith('C8-async/')]
    passed = passed and all(value['passed'] and not value['informative'] for value in required)
    (out / 'done.json').write_text(json.dumps(dict(passed=passed, fields=fields), indent=2))
    print(json.dumps(dict(passed=passed, fields=fields)))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
