"""Regenerate checkpoint metadata and reject an unverified oracle archive."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    checkpoint = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_CHECKPOINT')
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not all(value and Path(value).is_dir() for value in (source, checkpoint, venv)):
        return 77
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / 'tools/refactor_gate'))
    from reference_identity import source_identity
    revision = SGLANG_COMMIT
    manifest = os.environ.get('QVAC_GRID_TEST_UPSTREAM_TREE_MANIFEST')
    expected = source_identity(source, revision, manifest)
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        directory = Path(directory)
        output, identity = directory / 'metadata.json', directory / 'identity.json'
        command = [str(Path(venv) / 'bin/python'), '-B',
                   str(root / 'tools/aot/prepare_v41_engram_metadata.py'),
                   '--upstream', source, '--checkpoint', checkpoint,
                   '--upstream-revision', revision, '--output', str(output),
                   '--identity-output', str(identity)]
        if manifest:
            command += ['--upstream-tree-manifest', manifest]
        subprocess.run(command, check=True)
        metadata = json.loads(output.read_text())
        assert metadata['upstream_commit'] == revision
        assert json.loads(identity.read_text()) == expected
        for name, digest in metadata['input_sha256'].items():
            path = Path(checkpoint) / name
            assert digest == (hashlib.sha256(path.read_bytes()).hexdigest()
                              if path.is_file() else None), name
        assert len(metadata['multipliers']) == len(metadata['layer_ids'])
        assert len(metadata['primes']) == len(metadata['layer_ids'])
        assert len(metadata['token_map']) >= metadata['compressed_vocab_size']
        # A corrupt archive manifest must fail before generating any metadata.
        bad_manifest = directory / 'bad-tree.txt'
        bad_manifest.write_text('100644 blob ' + '0' * 40 + '\tpython/sglang/__init__.py\n')
        bad_output = directory / 'bad.json'
        bad_command = command[:command.index('--output')] + [
            '--output', str(bad_output), '--upstream-tree-manifest', str(bad_manifest)]
        result = subprocess.run(bad_command, capture_output=True, text=True)
        assert result.returncode != 0 and 'upstream source blob differs' in result.stderr
        assert not bad_output.exists()
    print('Engram recording identity, checkpoint hashes and corrupt-source rejection pass')
    return 0


if __name__ == '__main__':
    sys.exit(main())
