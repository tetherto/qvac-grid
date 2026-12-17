"""Source-verified SGLang mapper and quant-config selection; CPU only."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Optional
from types import SimpleNamespace


def main():
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    python = str(Path(venv, 'bin/python')) if venv else None
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    scratch = os.environ.get('TMPDIR')
    if not python or not source or not scratch:
        print('QVAC_GRID_TEST_SKIPPED: upstream venv/source/TMPDIR missing')
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]],
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES='')).returncode
    from sglang.srt.layers.quantization import modelopt_quant as mq
    from sglang.srt.layers.linear import LinearBase
    root = Path(source) / 'python/sglang/srt'
    assert Path(mq.__file__).read_bytes() == (root/'layers/quantization/modelopt_quant.py').read_bytes()
    paths = ['models/utils.py', 'models/glm5_next.py', 'models/glm5_next_nextn.py',
             'layers/quantization/modelopt_quant.py', 'model_loader/loader.py']
    print(json.dumps({'T_sha256': {p: hashlib.sha256((root/p).read_bytes()).hexdigest()
                                 for p in paths}}), flush=True)
    # Execute the unchanged source definitions without constructing GPU models.
    ns = dict(dataclass=dataclass, field=field, Optional=Optional)
    utils = ast.parse((root/'models/utils.py').read_text())
    mapper_cls = next(n for n in utils.body if isinstance(n, ast.ClassDef) and n.name == 'WeightsMapper')
    exec(compile('from __future__ import annotations\n' + ast.unparse(mapper_cls), 'T:WeightsMapper', 'exec'), ns)
    target = ast.parse((root/'models/glm5_next.py').read_text())
    cls = next(n for n in target.body if isinstance(n, ast.ClassDef) and n.name == 'Glm5NextForConditionalGeneration')
    decl = next(n for n in cls.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == 'hf_to_sglang_mapper' for t in n.targets))
    exec(compile(ast.unparse(decl), 'T:target', 'exec'), ns)
    target_mapper = ns['hf_to_sglang_mapper']
    ns['Glm5NextForConditionalGeneration'] = SimpleNamespace(hf_to_sglang_mapper=target_mapper)
    draft = ast.parse((root/'models/glm5_next_nextn.py').read_text())
    cls = next(n for n in draft.body if isinstance(n, ast.ClassDef) and n.name == 'Glm5NextForConditionalGenerationNextN')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_hf_to_sglang_mapper')
    method.decorator_list = []
    exec(compile(ast.unparse(method), 'T:nextn', 'exec'), ns)
    mappers = [('target', target_mapper)] + [(str(n), ns['get_hf_to_sglang_mapper'](
        None, SimpleNamespace(num_hidden_layers=n))) for n in (4, 64)]
    names = ['model.visual.blocks.0.attn.qkv', 'visual.blocks.0.attn.qkv', 'lm_head']
    for n in (0, 3, 4, 64):
        for root_name in ('model.language_model', 'model'):
            for module in ('self_attn.kv_b_proj', 'self_attn.q_b_proj',
                           'mlp.shared_experts.gate_proj', 'mlp.shared_experts.up_proj',
                           'mlp.experts.gate_proj', 'eh_proj', 'enorm', 'hnorm'):
                names.append(f'{root_name}.layers.{n}.{module}')
    for label, mapper in mappers:
        got = subprocess.check_output([sys.argv[2], label], input='\n'.join(names)+'\n', text=True).splitlines()
        assert got == [mapper._map_name(n) for n in names], label
    generic = ns['WeightsMapper'](
        orig_to_new_substr={'aa': 'short', 'aa.bb': 'root', 'drop': None},
        orig_to_new_prefix={'root': 'language_model', 'discard': None},
        orig_to_new_suffix={'.weight': '.tensor', '.skip': None})
    mappers.append(('generic', generic))
    mappers.append(('suffix_drop', ns['WeightsMapper'](orig_to_new_suffix={'': None})))
    names += ['aa.bb.weight', 'aa.bb.aa.bb.weight', 'drop.weight', 'discard.x',
              'plain.skip', 'language_model.x', 'plain', 'aaaa']
    for cls_name in ('ModelOptFp8LinearMethod', 'ModelOptFp4LinearMethod'):
        getattr(mq, cls_name).__init__ = lambda self, config: setattr(self, 'quant_config', config)
    probe = LinearBase(1, 1)
    results = []
    with tempfile.TemporaryDirectory(prefix='weight-mapper-', dir=scratch) as directory:
        for label, mapper in mappers:
            exclusions = ['model.language_model.layers.3.self_attn.*',
                          'model.language_model.layers.3.mlp.shared_experts.*',
                          'model.language_model.layers.64.*', 'model.language_model.layers.4.*',
                          'language_model.x', 'language_model.x', 'aa.bb.weight', 'drop.weight']
            for algo, config_cls in [('NVFP4', mq.ModelOptFp4Config), ('FP8', mq.ModelOptFp8Config),
                                     ('MIXED_PRECISION', mq.ModelOptMixedPrecisionConfig)]:
                # The reference loader supplies this even when the model has no
                # packed projections. Keep both oracles on the same loader
                # contract.
                data = dict(quant_algo=algo, group_size=16, exclude_modules=exclusions,
                            packed_modules_mapping={})
                if algo == 'MIXED_PRECISION':
                    data['quantized_layers'] = {name: dict(quant_algo='NVFP4', group_size=16)
                                                for name in names}
                for apply in (False, True):
                    for nested in (False, True):
                        name = f'{label}-{algo}-{apply}-{nested}'
                        path = Path(directory)/name
                        path.mkdir()
                        if nested:
                            (path/'config.json').write_text('{}')
                            (path/'hf_quant_config.json').write_text(json.dumps({'quantization': data}))
                            oracle_config = dict(quantization=data, packed_modules_mapping={})
                        else:
                            (path/'config.json').write_text(json.dumps({'quantization_config': data}))
                            oracle_config = data
                        qc = config_cls.from_config(oracle_config)
                        if apply:
                            qc.apply_weight_name_mapper(mapper)
                        row = dict(name=name, config=qc.get_name(), methods={}, exclude_modules=qc.exclude_modules)
                        if apply:
                            row['mapper'] = {key: list(getattr(mapper, key).items()) for key in
                                             ('orig_to_new_substr', 'orig_to_new_prefix', 'orig_to_new_suffix')}
                            row['mapped_names'] = [[n, mapper._map_name(n)] for n in names]
                        for prefix in names:
                            try:
                                row['methods'][prefix] = type(qc.get_quant_method(probe, prefix)).__name__
                            except Exception as e:
                                row['methods'][prefix] = {'error': str(e)}
                        results.append(row)
        (Path(directory)/'cases.json').write_text(json.dumps(dict(packed_modules_mapping={}, cases=results)))
        return subprocess.run([sys.argv[1], directory]).returncode


if __name__ == '__main__':
    sys.exit(main())
