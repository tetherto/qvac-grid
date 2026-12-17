"""CPU replay of SGLang's GLM fusion gate with loader-mapped checkpoint metadata."""
import ast
from dataclasses import dataclass, field
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Optional


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if not source or not python or not os.environ.get("TMPDIR"):
        print("QVAC_GRID_TEST_SKIPPED: T source/Python and scratch directory required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, sys.argv[1]],
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES="")).returncode
    root = Path(source) / "python/sglang/srt"
    sys.path.insert(0, str(root.parent.parent))
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
    # Evaluate unchanged source methods without constructing a GPU model.
    tree = ast.parse((root / "models/glm5_next.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "Glm5NextForConditionalGeneration")
    gate = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name == "shared_experts_fusion_disable_reason")
    gate.decorator_list = []
    mapper_decl = next(n for n in cls.body if isinstance(n, ast.Assign)
                       and any(isinstance(x, ast.Name) and x.id == "hf_to_sglang_mapper"
                               for x in n.targets))
    utils = ast.parse((root / "models/utils.py").read_text())
    mapper = next(n for n in utils.body if isinstance(n, ast.ClassDef) and n.name == "WeightsMapper")
    ns = dict(dataclass=dataclass, field=field, Optional=Optional, _is_cuda=True,
              get_parallel=lambda: SimpleNamespace(moe_ep_size=1),
              get_moe_a2a_backend=lambda: SimpleNamespace(is_deepep=lambda: False))
    exec(compile("from __future__ import annotations\n" + ast.unparse(mapper), "T:mapper", "exec"), ns)
    exec(compile(ast.unparse(mapper_decl), "T:mapper-declaration", "exec"), ns)
    exec(compile(ast.unparse(gate), "T:GLM-fusion-gate", "exec"), ns)
    exclusions = [[], ["model.language_model.layers.*.mlp.shared_experts*"],
                  ["model.language_model.layers.4.mlp.shared_experts*"],
                  ["model.language_model.layers.*.mlp.*"],
                  ["model.language_model.layers.0.mlp.shared_experts*"],
                  ["model.layers.3.mlp.shared_experts*", "model.layers.3.mlp.experts*"]]
    cases = 0
    with tempfile.TemporaryDirectory() as directory:
        for count, major, backend, excluded in itertools.product(
                (0, 1, 2), (7, 9), ("marlin", "flashinfer_trtllm"), exclusions):
            text = dict(n_shared_experts=count, first_k_dense_replace=3, num_hidden_layers=6)
            qc = dict(quant_algo="NVFP4", group_size=16, exclude_modules=excluded)
            config = dict(architectures=["Glm5NextForConditionalGeneration"],
                          model_type="glm5_next", text_config=text, quantization_config=qc)
            quant = ModelOptFp4Config.from_config(qc)
            quant.apply_weight_name_mapper(ns["hf_to_sglang_mapper"])
            ns["_device_sm"] = major * 10
            reason = ns[gate.name](None, SimpleNamespace(text_config=SimpleNamespace(**text)), quant)
            expected = dict(reason=reason, count=count if reason is None and backend == "marlin" else 0)
            (Path(directory) / "config.json").write_text(json.dumps(config))
            result = subprocess.run([sys.argv[1], directory, str(major), backend],
                                    capture_output=True, text=True, check=True)
            actual = json.loads(result.stdout)
            assert actual == expected, (config, major, backend, actual, expected)
            cases += 1
    print(f"PASS {cases} mapped GLM shared-expert configurations against T")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
