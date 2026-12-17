"""Compare capture ownership and FULL logits routing with immutable SGLang bodies."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if not source or not python or not Path(source).is_dir() or not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: upstream source/venv required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(1)
    gpu = "--gpu" in sys.argv
    if gpu and not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required")
        return 77
    root = Path(source) / "python/sglang/srt/layers"
    path = root / "aux_hidden_states.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "29d2f3c202a8e870d1ff230462c32dc17703ecd935730982fc4e4068ccab06b7"
    spec = importlib.util.spec_from_file_location("target_aux", path)
    aux = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aux)
    path = root / "logits_processor.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "4137f309ab25b4fdc01e7224def41a0e3ec19ee5d413af18cac12ba1b1a1afe2"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "LogitsProcessor")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_get_hidden_states_to_store")
    scope = dict(torch=torch, pack_aux_hidden_states=aux.pack_aux_hidden_states)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[])), str(path), "exec"), scope)
    store = scope[method.name]
    cases, tensors = [], {}
    for rows in (0, 1, 8):
        for n in (1, 3):
            for dtype in (torch.float32, torch.bfloat16):
                for packed in (False, True):
                    for supplied in (False, True):
                        idx = str(len(cases))
                        cases.append(dict(id=idx, rows=rows, n=n, packed=packed, supplied=supplied))
                        x = torch.arange(rows * 16, dtype=torch.float32).reshape(rows, 16).to(dtype)
                        tensors[idx + ".input"] = x
                        for change in (0, 1):
                            # Strided borrowed input and an owned result alternate.
                            source_tensor = x.clone() + change
                            out = torch.empty((rows, n * 8), dtype=dtype) if supplied else None
                            collector = aux.AuxHiddenStatePacker(n, out) if packed else aux.AuxHiddenStateList()
                            for k in range(n):
                                value = source_tensor[:, ::2] if k % 2 == 0 else source_tensor[:, ::2] + k
                                collector.capture(value, owned=bool(k % 2))
                                source_tensor.add_(2)
                            collection = collector.finalize() if packed else collector
                            result = aux.pack_aux_hidden_states(collection)
                            tensors[f"{idx}.{change}.capture"] = result.contiguous().clone()
                            final = torch.arange(rows * 8, dtype=dtype).reshape(rows, 8) + 20 + change
                            for enabled in (False, True):
                                mode = SimpleNamespace(need_capture=lambda: enabled, is_full=lambda: True)
                                stored = store(None, final, None, collection, final, None, collection,
                                               None, SimpleNamespace(capture_hidden_mode=mode))
                                assert (stored is None) == (not enabled)
                                if enabled:
                                    tensors[f"{idx}.{change}.stored"] = stored.contiguous().clone()
                            tensors[f"{idx}.{change}.final"] = final
    # Reference rejection boundaries, including zero captures and supplied
    # buffer shape/dtype.
    rejects = []
    for name in ("empty", "partial", "shape", "dtype", "excess", "empty_list"):
        try:
            x = torch.ones((2, 8))
            p = aux.AuxHiddenStatePacker(0 if name == "empty" else 2,
                torch.empty((2, 15)) if name == "shape" else
                torch.empty((2, 16), dtype=torch.bfloat16) if name == "dtype" else None)
            if name == "empty_list": aux.pack_aux_hidden_states([])
            if name != "empty": p.append(x)
            if name == "excess": p.extend([x, x])
            p.finalize()
        except (ValueError, RuntimeError):
            rejects.append(name)
    assert len(rejects) == 6
    with tempfile.TemporaryDirectory(prefix="aux-hidden-") as temporary:
        directory = Path(temporary)
        save_file(tensors, str(directory / "model.safetensors"))
        (directory / "cases.json").write_text(json.dumps(cases))
        return subprocess.run([sys.argv[1], str(directory), "cuda:0" if gpu else "cpu"]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
