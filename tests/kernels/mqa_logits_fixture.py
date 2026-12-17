#!/usr/bin/env python3
"""Record pinned DeepGEMM legacy FP8 contiguous/paged MQA dispatch."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch
import deep_gemm
from safetensors.torch import save_file


def captured_operands(directory):
    shapes = {}
    for line in (directory / "shape.tsv").read_text().splitlines():
        name, dtype, *shape = line.split()
        if name in {"index_q", "index_keys", "index_w"}:
            if dtype != "BFloat16":
                raise ValueError(f"{name} must contain BF16 operands")
            shapes[name] = tuple(map(int, shape))

    def load(name):
        raw = bytearray((directory / f"{name}.bin").read_bytes())
        return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shapes[name]).cuda()

    return (load("index_q"), load("index_keys"), load("index_w"))


def captured_case(directory):
    def encode(tensor):
        scale = torch.exp2(torch.ceil(torch.log2(tensor.float().abs().amax(-1).clamp_min(1e-10) / 448)))
        values = (tensor.float() / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
        if not torch.equal(tensor.float(), values.float() * scale.unsqueeze(-1)):
            raise ValueError("the captured operands must round-trip through FP8 exactly")
        return values, scale

    queries, keys, head_weights = captured_operands(directory)
    q, qs = encode(queries)
    k, scales = encode(keys)
    weights = head_weights.float() * qs
    rows, page = q.size(0) // 2, 64
    keys, dim = k.shape
    if not rows or keys % page or q.size(2) != dim or keys < rows:
        raise ValueError("capture must contain two query sets and whole KV pages")
    pages = keys // page
    packed = torch.cat((k.view(torch.uint8).reshape(pages, -1),
                        scales.view(torch.uint8).reshape(pages, -1)), dim=1)
    table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(rows, 1)
    table[1::2] = table[1::2].flip([1])
    lengths = torch.arange(keys - rows + 1, keys + 1, device="cuda", dtype=torch.int32).view(-1, 1)
    for row, length in enumerate((1, page, 4 * page + 1)[:rows]):
        lengths[row] = min(length, keys)
    meta = deep_gemm.get_paged_mqa_logits_metadata(lengths, page, deep_gemm.get_num_sms())
    valid = torch.arange(keys, device="cuda") < lengths
    case = dict(layout=torch.tensor(3), weights=weights[:rows], key=packed, lengths=lengths,
                metadata=meta, table=table, valid=valid.to(torch.uint8))
    for suffix, query in (("", q[:rows]), ("2", q[rows:2 * rows])):
        logits = deep_gemm.fp8_paged_mqa_logits(query.unsqueeze(1), packed.view(pages, page, 1, dim + 4),
                                                weights[:rows], lengths, table, meta, keys)
        case["query" + suffix] = query
        case["output" + suffix] = logits.masked_fill(~valid, 0)
    return {name: tensor.cpu().contiguous() for name, tensor in case.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture", type=Path, help="append captured BF16 index operands and shape.tsv")
    args = parser.parse_args()
    specs = Path(__file__).resolve().parents[2] / "kernels/specs/compiler_releases.json"
    version = importlib.metadata.version("sgl-deep-gemm")
    if version != json.loads(specs.read_text())["sgl_deep_gemm_version"]:
        raise ValueError(f"installed sgl-deep-gemm {version} differs from the runtime pin")
    torch.manual_seed(119)
    data = {}
    cases = 0
    for heads in (32, 64):
        for rows in (1, 7):
            for layout in (0, 1, 2, 3):  # dense, cleaned dense, compressed, paged
                prefix = f"case{cases}."
                key = (torch.randn(640, 128, device="cuda") * .1).to(torch.float8_e4m3fn)
                scale = torch.rand(640, device="cuda") * .2 + .9
                weights = torch.randn(rows, heads, device="cuda")
                start = (torch.arange(rows, device="cuda", dtype=torch.int32) % 3) * 64
                end = torch.minimum(start + 347, torch.full_like(start, 600))
                data[prefix + "layout"] = torch.tensor(layout)
                data[prefix + "weights"] = weights.cpu()
                if layout == 3:
                    packed = torch.cat((key.view(torch.uint8).reshape(10, -1),
                                        scale.reshape(10, 64).view(torch.uint8)), dim=1).contiguous()
                    lengths = end.reshape(rows, 1).contiguous()
                    table = torch.arange(10, device="cuda", dtype=torch.int32).repeat(rows, 1)
                    data[prefix + "key"] = packed.cpu()
                    data[prefix + "lengths"] = lengths.cpu()
                    data[prefix + "table"] = table.cpu()
                    meta = deep_gemm.get_paged_mqa_logits_metadata(lengths, 64, deep_gemm.get_num_sms())
                    data[prefix + "metadata"] = meta.cpu()
                else:
                    data[prefix + "key"] = key.cpu()
                    data[prefix + "scale"] = scale.cpu()
                    data[prefix + "start"] = start.cpu()
                    data[prefix + "end"] = end.cpu()
                for suffix in ("", "2"):
                    query = (torch.randn(rows, heads, 128, device="cuda") * .1).to(torch.float8_e4m3fn)
                    data[prefix + "query" + suffix] = query.cpu()
                    if layout == 3:
                        # The deep_gemm API keeps the logical paged-cache rank;
                        # native serving passes the same packed bytes flattened.
                        output = deep_gemm.fp8_paged_mqa_logits(query.unsqueeze(1),
                            packed.view(10, 64, 1, 132),
                            weights, lengths, table, meta, 640)
                        valid = torch.arange(640, device="cuda")[None, :] < lengths
                    else:
                        output = deep_gemm.fp8_mqa_logits(query, (key, scale), weights, start, end,
                            clean_logits=layout == 1, max_seqlen_k=640 if layout == 2 else 0)
                        columns = torch.arange(640, device="cuda")[None, :]
                        valid = (columns >= (0 if layout == 2 else start[:, None])) & (
                            columns < (end - start if layout == 2 else end)[:, None])
                    # Undefined padding is deliberately excluded, never zeroed by serving.
                    if layout == 1:
                        valid = torch.ones_like(output, dtype=torch.bool)
                    data[prefix + "valid"] = valid.cpu().to(torch.uint8)
                    data[prefix + "output" + suffix] = output.masked_fill(~valid, 0).cpu().contiguous()
                cases += 1
    if args.capture:
        data.update({f"case{cases}.{name}": t for name, t in captured_case(args.capture).items()})
        cases += 1
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(data, str(args.output / "model.safetensors"))
    (args.output / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in data}}))
    include = Path(deep_gemm.__file__).parent / "include/deep_gemm"
    (args.output / "source.json").write_text(json.dumps(dict(
        version=version, cases=cases,
        gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
        sources={str(p.relative_to(include)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in include.rglob("*.cuh") if "mqa_logits" in p.name},
        sha256=hashlib.sha256((args.output / "model.safetensors").read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
