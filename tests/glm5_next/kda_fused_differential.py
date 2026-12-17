#!/usr/bin/env python3
"""SGLang's fused KDA: eager, changed graph inputs, reload and envelope-strided pools."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    manifest = os.environ.get("QVAC_GRID_TEST_DSA_MANIFEST")
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if not manifest or not source or not python or not os.environ.get("TMPDIR"):
        print("QVAC_GRID_TEST_SKIPPED: GLM package manifest, upstream source/venv or TMPDIR missing")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, sys.argv[1]]).returncode
    sys.path.insert(0, str(Path(source) / "python"))
    import torch
    from safetensors.torch import save_file
    from sglang.kernels.ops.attention.kda_fused_decode import kda_fused_decode
    with tempfile.TemporaryDirectory() as directory:
        comparisons = 0
        for heads in (3, 6, 8, 12, 16):
            for batch in (1, 4):
                values = {}
                seg = heads * 128
                for variant in range(2):
                    torch.manual_seed(500 + heads + batch + variant)
                    rand = lambda *shape, dtype=torch.bfloat16: torch.randn(*shape, dtype=dtype, device="cuda") * 0.1
                    qkv, a, b, gate = rand(batch, 3*seg), rand(batch, seg), rand(batch, heads), rand(batch, seg)
                    weight, al, dt, norm = rand(3*seg, 4, dtype=torch.float32), rand(heads, dtype=torch.float32), rand(seg, dtype=torch.float32), 1 + rand(128, dtype=torch.float32)
                    # Two interleaved layers; inner state contiguous, slot pitch arbitrary.
                    state = rand(batch+3, 2, heads, 128, 128, dtype=torch.float32)[:, 1]
                    conv = rand(batch+3, 2, 3, 3*seg)[:, 1]
                    indices = torch.arange(batch, dtype=torch.int32, device="cuda") + 1
                    if variant:
                        indices = indices.flip(0).contiguous()
                        indices[-1] = -1
                    case = dict(qkv=qkv, a=a, b=b, gate=gate, weight=weight, al=al, dt=dt,
                                norm=norm, state=state.clone(), conv=conv.clone(), indices=indices)
                    wt = weight.t()
                    output = kda_fused_decode(qkv, a, b, conv, wt[:, :seg].contiguous(),
                        wt[:, seg:2*seg].contiguous(), wt[:, 2*seg:].contiguous(),
                        torch.zeros(3*seg, device="cuda"), al, dt, gate, norm, state,
                        indices, 128**-0.5, 1e-5, -5.0)
                    case.update(output=output, state_after=state, conv_after=conv)
                    values.update({f"v{variant}.{key}": value.cpu().contiguous() for key, value in case.items()})
                fixture = Path(directory) / f"h{heads}-b{batch}.safetensors"
                save_file(values, fixture)
                subprocess.run([sys.argv[1], manifest, str(fixture)], check=True)
                comparisons += 9
        print(f"{comparisons} exact T fused KDA comparisons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
