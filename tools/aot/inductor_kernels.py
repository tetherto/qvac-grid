"""Record original Inductor launches for native execution; never rewrite kernels.

Only source-hashed, shape-only tensor programs declared in the recipe are
accepted. Compilation runs in the sidecar child. The returned plan describes
storage aliases and CUDA arguments, not Python execution in the server.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import kernel_specs
from inductor_reference import source_function


def recipe(name, source_root):
    spec = json.loads((kernel_specs.directory() / "inductor_kernels.json").read_text())
    item = spec["operations"][name]
    path = Path(source_root) / item["source"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != item["sha256"]:
        raise ValueError(f"Inductor source mismatch: {item['source']}")
    return item, path


def record(entry, source_root, output):
    import torch
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    spec, source = recipe(entry["operation"], source_root)
    function = source_function(source, spec["function"], dict(torch=torch, Optional=Optional))
    compiled = torch.compile(function, dynamic=True)

    def tensors(descriptions):
        return tuple(torch.empty_strided(d["shape"], d["stride"],
            dtype=getattr(torch, d["dtype"]), device="cuda").fill_(1) for d in descriptions)

    # Dynamic reduction code depends on the shapes which first compiled it.
    # Reproduce that history, including after a cache miss or sidecar restart.
    for shapes in entry["history"]:
        compiled(*tensors(shapes))
    inputs = tensors(entry["inputs"])
    compiled(*inputs)
    buffers, storage_ids, retained, launches = [], {}, [], []

    def pointer(tensor):
        storage = tensor.untyped_storage()
        address = storage.data_ptr()
        if address not in storage_ids:
            storage_ids[address] = len(buffers)
            buffers.append(dict(bytes=storage.nbytes()))
            retained.append(tensor)  # Prevent unrelated allocator address reuse.
        return dict(buffer=storage_ids[address], offset=tensor.data_ptr() - address)

    for index, tensor in enumerate(inputs):
        ref = pointer(tensor)
        if "input" in buffers[ref["buffer"]]:
            raise ValueError("aliased operation inputs are not supported")
        buffers[ref["buffer"]]["input"] = index
    original = CachingAutotuner.run

    def capture(self, *args, **kwargs):
        if len(self.launchers) != 1 or len(self.compile_results) != 1:
            raise ValueError("Inductor launch was not warmed before recording")
        launcher = self.launchers[0]
        result = self.compile_results[0]
        kernel = result.kernel
        if not getattr(launcher, "_is_static", False):
            raise ValueError("Inductor recording requires the pinned static CUDA launcher")
        names = [n for i, n in enumerate(kernel.arg_names) if i not in kernel.full_constexprs]
        signature = result.compile_meta["signature"]
        scope = launcher.__globals__
        original_runner = scope["runner"]

        def run(*values):
            actual = values[4:]
            if len(actual) != len(names):
                raise ValueError("Inductor CUDA argument count differs from compiler metadata")
            parameters = []
            for name, value in zip(names, actual):
                dtype = signature[name]
                if isinstance(value, torch.Tensor):
                    if not dtype.startswith("*"):
                        raise ValueError("Inductor pointer signature mismatch")
                    parameters.append(dict(type="pointer", **pointer(value)))
                elif dtype in ("i32", "i64", "fp32"):
                    parameters.append(dict(type=dtype, value=value))
                else:
                    raise ValueError(f"unsupported Inductor CUDA argument: {dtype}")
            if not kernel.cubin_path:
                result.reload_cubin_path()
            binary = Path(kernel.cubin_path).read_bytes()
            sha = hashlib.sha256(binary).hexdigest()
            cubin = output / (sha + ".cubin")
            cubin.write_bytes(binary)
            launches.append(dict(cubin=str(cubin), sha256=sha, symbol=kernel.name,
                threads=launcher.config.num_warps * self.device_props.warp_size,
                shared=launcher.shared, grid=list(values[:3]), arguments=parameters))
            return original_runner(*values)

        scope["runner"] = run
        fast = self._cached_launcher
        self._cached_launcher = None
        try:
            return original(self, *args, **kwargs)
        finally:
            scope["runner"] = original_runner
            self._cached_launcher = fast

    CachingAutotuner.run = capture
    try:
        result = compiled(*inputs)
    finally:
        CachingAutotuner.run = original
    torch.cuda.synchronize()
    if not launches or not isinstance(result, torch.Tensor):
        raise ValueError("Inductor operation must return one tensor through recorded launches")
    out = dict(**pointer(result), shape=list(result.shape), stride=list(result.stride()),
               dtype=str(result.dtype).removeprefix("torch."))
    return dict(buffers=buffers, launches=launches, output=out,
                source_sha256=spec["sha256"], entry=entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = record(json.loads(args.entry), os.environ["QVAC_GRID_SGLANG_SOURCE_DIR"], args.output)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
