#!/usr/bin/env python3
"""Build checkpoint-bound Engram metadata with SGLang's tokenizer and RNG setup.

Run at package creation with the reference venv's Python, never in serving.
Add the output as the verified package data file `engram_metadata`.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--upstream-revision', '--revision', dest='upstream_revision', default=PIN,
                        help='exact upstream revision (defaults to the production pin)')
    parser.add_argument('--upstream-tree-manifest', '--tree-manifest', dest='upstream_tree_manifest', type=Path,
                        help='Verified git ls-tree for an archived oracle')
    parser.add_argument('--identity-output', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'refactor_gate'))
    from reference_identity import source_identity
    identity = source_identity(args.upstream, args.upstream_revision, args.upstream_tree_manifest)
    sys.path.insert(0, str(args.upstream / 'python'))
    from transformers import AutoTokenizer
    from sglang.srt.configs.deepseek_v41 import DeepseekV41Config
    from sglang.srt.layers.engram import EngramHasher, EngramLayout
    checkpoint = args.checkpoint.resolve()
    config = DeepseekV41Config(**json.loads((checkpoint / 'config.json').read_text()))
    layout = EngramLayout.from_config(config)
    if layout is None:
        parser.error('checkpoint has no Engram layers')
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    hasher = EngramHasher(layout, tokenizer, config.engram_pad_token_id, config.engram_compressed_vocab_size)
    inputs = {}
    for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json']:
        path = checkpoint / name
        inputs[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    output = dict(format_version=1, upstream_commit=args.upstream_revision, input_sha256=inputs,
                  source_identity=identity,
                  layer_ids=list(layout.layer_ids), max_ngram_size=layout.max_ngram_size,
                  n_heads=layout.n_heads, compressed_vocab_size=config.engram_compressed_vocab_size,
                  pad_id=hasher.pad_id)
    for name in ['token_map', 'multipliers', 'primes', 'offsets']:
        output[name] = getattr(hasher, name).cpu().tolist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, separators=(',', ':')) + '\n')
    if args.identity_output:
        args.identity_output.parent.mkdir(parents=True, exist_ok=True)
        args.identity_output.write_text(json.dumps(identity, indent=2) + '\n')
    print(f'Engram metadata: {len(output["token_map"])} tokens, {len(layout.layer_ids)} layers; {args.output}')

if __name__ == '__main__':
    main()
