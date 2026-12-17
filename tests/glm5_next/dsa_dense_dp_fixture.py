"""Record SGLang's dense DSA with physical MLP padding and packed live lengths."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream-tree-manifest", type=Path)
    args = parser.parse_args()
    import sglang
    from sglang.srt.layers.attention import dsa_backend

    root = Path(sglang.__file__).resolve().parents[2]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/refactor_gate"))
    from reference_identity import source_identity
    identity = source_identity(root, SGLANG_COMMIT,
                               args.upstream_tree_manifest)
    assert torch.cuda.get_device_capability() == (9, 0)
    torch.manual_seed(4319)
    tensors, records = {}, []
    backend = SimpleNamespace(device_sm_major=9)
    with torch.inference_mode():
        for heads in (16, 32, 64):
            for dim, value_dim in ((128, 128), (192, 128)):
                for prefix in (False, True):
                    for padding in (0, 1, 3, 8):
                        qs = [3, 5]
                        lens = [11, 17] if prefix else qs
                        capacity, bs = 256, len(qs)
                        table = torch.arange((bs + 1) * capacity, device="cuda",
                                             dtype=torch.int32).reshape(bs + 1, capacity)
                        table[0].zero_()
                        rows = torch.arange(1, bs + 1, device="cuda", dtype=torch.int64)
                        seq = torch.tensor(lens, device="cuda", dtype=torch.int32)
                        queries = torch.tensor(qs, device="cuda", dtype=torch.int32)
                        cu_q = torch.tensor([0, qs[0], sum(qs)], device="cuda", dtype=torch.int32)
                        cu_k = torch.tensor([0, lens[0], sum(lens)], device="cuda", dtype=torch.int32)
                        metadata = SimpleNamespace(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                            max_seq_len_q=max(qs), max_seq_len_k=max(lens))
                        layer = SimpleNamespace(tp_q_head_num=heads, tp_k_head_num=heads,
                            tp_v_head_num=heads, head_dim=dim, v_head_dim=value_dim,
                            scaling=dim ** -.5)
                        q = torch.randn((sum(qs) + padding, heads, dim),
                                        device="cuda", dtype=torch.bfloat16)
                        # With a prefix, the model gathers precisely the packed
                        # cached/live K/V. Without one, projected K/V retain padding.
                        kv_padding = 0 if prefix else padding
                        kv = torch.randn((sum(lens) + kv_padding, heads, dim + value_dim),
                                         device="cuda", dtype=torch.bfloat16)
                        output = dsa_backend.DeepseekSparseAttnBackend._forward_standard_mha(
                            backend, q, kv[..., :dim], kv[..., dim:], layer,
                            SimpleNamespace(batch_size=bs), metadata)
                        assert output.shape == (q.shape[0], heads, value_dim)
                        live = output[:sum(qs)]
                        assert torch.isfinite(live).all()
                        p = f"case{len(records)}."
                        values = dict(meta=torch.tensor([bs, heads, dim, value_dim, capacity,
                            2048, 131072, True, False, True, False], dtype=torch.int64),
                            table=table, rows=rows, lengths=seq, queries=queries,
                            cu_q=cu_q, cu_k=cu_k, q=q, kv=kv, live_output=live,
                            indices=torch.cat([table[i + 1, :n] for i, n in enumerate(lens)]).long())
                        for name, value in values.items():
                            tensors[p + name] = value.detach().cpu().contiguous().clone()
                        records.append(dict(heads=heads, dim=dim, value_dim=value_dim,
                                            prefix=prefix, padding=padding))
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output / "model.safetensors"))
    (args.output / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {name: "model.safetensors" for name in tensors}}, indent=2))
    source = Path(inspect.getfile(dsa_backend))
    identity["dsa_backend_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    (args.output / "identity.json").write_text(json.dumps(identity, indent=2))
    (args.output / "cases.json").write_text(json.dumps(records, indent=2))
    print(f"PASS recorded {len(records)} T dense DSA padded/unpadded cases")


if __name__ == "__main__":
    main()
