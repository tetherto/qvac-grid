"""Record SGLang's SM10x DSA MHA_ONE_SHOT, including prefixed rows."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import sglang
    import flashinfer.prefill
    from sglang.srt.layers.attention import dsa_backend
    root = Path(sglang.__file__).resolve().parents[2]
    path = Path(inspect.getfile(dsa_backend))
    relative = str(path.relative_to(root))
    expected = subprocess.check_output(["git", "-C", str(root), "show", f"{PIN}:{relative}"])
    assert path.read_bytes() == expected, path
    torch.manual_seed(100)
    tensors, cases = {}, []
    workspace_bytes = 384 * 1024 * 1024
    workspace = torch.empty(workspace_bytes, device="cuda", dtype=torch.uint8)
    major, _ = torch.cuda.get_device_capability()
    assert major >= 10
    backend = SimpleNamespace(device_sm_major=major, workspace_buffer=workspace)
    with torch.inference_mode():
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            for heads in (16, 32):
                for prefixed in (False, True):
                    qlens = [1, 17, 257]
                    lens = [19, 65, 513] if prefixed else qlens
                    cu_q = torch.tensor([0] + qlens, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
                    cu_k = torch.tensor([0] + lens, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
                    lengths = torch.tensor(lens, device="cuda", dtype=torch.int32)
                    metadata = SimpleNamespace(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                        cache_seqlens_int32=lengths, max_seq_len_q=max(qlens), max_seq_len_k=max(lens))
                    layer = SimpleNamespace(tp_q_head_num=heads, tp_k_head_num=heads,
                        tp_v_head_num=heads, head_dim=256, v_head_dim=256, scaling=256**-.5)
                    record = dict(meta=torch.tensor([workspace_bytes, int(dtype == torch.float8_e4m3fn)]),
                                  seq_lens=torch.tensor(lens), qlens=torch.tensor(qlens), cu_q=cu_q, cu_k=cu_k)
                    for repeat in (0, 1):
                        suffix = "2" if repeat else ""
                        query = torch.randn(sum(qlens), heads, 256, device="cuda", dtype=torch.bfloat16) * .25
                        # kv_b projection supplies K/V views with a 2*D head stride.
                        expanded = torch.randn(sum(lens), heads, 512, device="cuda", dtype=torch.bfloat16) * .25
                        key, value = expanded.split(256, dim=-1)
                        output = dsa_backend.DeepseekSparseAttnBackend._forward_standard_mha(
                            backend, query, key, value, layer, SimpleNamespace(batch_size=len(lens)), metadata)
                        assert torch.isfinite(output).all()
                        for name, tensor in dict(query=query, key=key, value=value, output=output).items():
                            record[name + suffix] = tensor
                    prefix = f"case{len(cases)}."
                    for name, tensor in record.items():
                        tensors[prefix + name] = tensor.cpu().contiguous().clone()
                    cases.append(dict(dtype=str(dtype), heads=heads, prefixed=prefixed))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "model.safetensors"
    save_file(tensors, str(path))
    (args.output / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: path.name for k in tensors}}))
    flashinfer_source = Path(inspect.getfile(flashinfer.prefill))
    (args.output / "source.json").write_text(json.dumps(dict(pin=PIN,
        sources={relative: hashlib.sha256(expected).hexdigest(), str(flashinfer_source): hashlib.sha256(flashinfer_source.read_bytes()).hexdigest()},
        cases=cases, sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2))
    print(f"PASS recorded {len(cases)} pinned DSA TRT-LLM dense cases", flush=True)


if __name__ == "__main__":
    main()
