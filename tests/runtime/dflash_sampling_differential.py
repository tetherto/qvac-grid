"""SGLang's chain sampler: classic/block/split kernels and selector commit."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    manifest = os.environ.get("QVAC_GRID_TEST_DFLASH_MANIFEST")
    if not all((source, python, manifest, os.environ.get("TMPDIR"))) or not all(
            Path(p).exists() for p in (source, python, manifest)):
        print("QVAC_GRID_TEST_SKIPPED: upstream source/venv/package/workspace TMPDIR required")
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([python, __file__, *sys.argv[1:]]).returncode
    import torch
    from safetensors.torch import save_file
    if not torch.cuda.is_available():
        return 77
    root = Path(source) / "python"
    path = root / "sglang/kernels/ops/speculative/reject_sampling.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "00b12fdf11cfed3c6c4ef653e5da97783c3bdb26dfe59eaec224689666176e4d"
    sys.path.insert(0, str(root))
    from sglang.kernels.ops.speculative.reject_sampling import chain_speculative_sampling_triton, _should_split_final_sampling
    from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp, accept_sampling
    from types import SimpleNamespace
    accept_source = root / "sglang/kernels/ops/speculative/dspark/dspark_accept.py"
    assert hashlib.sha256(accept_source.read_bytes()).hexdigest() == "b5902cc33d0ef04797070d534cacd00355ca52a8522fa939b6cf273c82a3258d"
    torch.manual_seed(4701)
    device = torch.device("cuda:0")
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    # Include both sides of the actual hardware dispatch bound, non-power-of-2
    # vocabularies, strided inputs, and a realistic sparse-selector vocabulary.
    shapes = [(b, w, v) for b in (1, 8) for w in (2, 8) for v in (97, 4097, 8193)]
    shapes += [(sms-1, 2, 4097), (sms, 2, 4097), (1, 8, 248320)]
    with tempfile.TemporaryDirectory(prefix="dflash-sampling-") as directory:
        directory = Path(directory)
        count = 0
        for bs, width, vocab in shapes:
            for block in (False, True):
                case = directory / str(count)
                case.mkdir()
                count += 1
                for version in range(3):
                    candidates = torch.randint(vocab, (bs, width), device=device)
                    k = min(vocab, 5)
                    # Unique sparse IDs per row, with positive proposal mass.
                    ids = (candidates[:, 1:, None] + torch.arange(k, device=device)) % vocab
                    q = torch.rand(bs, width-1, k, device=device).softmax(-1)
                    dense = torch.zeros(bs, width-1, vocab, device=device).scatter_(-1, ids, q)
                    probs = torch.rand(bs, width, vocab, device=device)
                    probs /= probs.sum(-1, keepdim=True)
                    if version == 1:  # every proposal accepted
                        probs[:, :-1] = dense
                    elif version == 2:  # mixed partial and zero acceptance
                        for row in range(bs):
                            n = row % width
                            probs[row, :n] = dense[row, :n]
                    uniforms = torch.rand(bs, width-1, device=device)
                    final = torch.rand(bs, device=device)
                    # Exercise pointer strides rather than silently cloning them.
                    candidates = torch.stack((candidates, candidates), -1)[..., 0]
                    probs = torch.stack((probs, probs), -1)[..., 0]
                    uniforms = torch.stack((uniforms, uniforms), -1)[..., 0]
                    retrieve = torch.arange(bs*width, device=device).view(bs, width)
                    predict = torch.full((bs*width,), -1, dtype=torch.int32, device=device)
                    index = torch.full((bs, width), -1, dtype=torch.int32, device=device)
                    length = torch.full((bs,), -1, dtype=torch.int32, device=device)
                    chain_speculative_sampling_triton(predict, index, length, candidates,
                        retrieve, None, None, uniforms, final, probs, dense, 1., 1., True,
                        block_verification=block)
                    bonus = predict[index[torch.arange(bs, device=device), length.long()].long()].long()
                    values = dict(candidates=candidates, target=probs, ids=ids, q=q,
                        uniforms=uniforms, final=final, predict=predict, index=index,
                        length=length, bonus=bonus, config=torch.tensor([block,
                            not block and _should_split_final_sampling(bs, (vocab+4095)//4096, device)]))
                    # Safetensors stores bool metadata explicitly as int64.
                    values["config"] = values["config"].long()
                    save_file({k: v.cpu().contiguous().clone() for k, v in values.items()}, str(case / f"{version}.safetensors"))
        for bs, width, vocab in ((1, 2, 97), (8, 8, 4097), (1, 8, 248320), (8, 2, 8193)):
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                for block in (False, True):
                    case = directory / str(count)
                    case.mkdir()
                    seed = 4800 + count
                    count += 1
                    with torch.random.fork_rng(devices=[0]):
                        torch.cuda.manual_seed(seed)
                        rng = torch.cuda.get_rng_state()
                    for version in range(3):
                        logits = torch.randn(bs*width, vocab, device=device, dtype=dtype) * (1 + version)
                        logits = torch.stack((logits, logits), -1)[..., 0]
                        temperatures = torch.linspace(.17, 1.7, bs, device=device)[:, None]
                        candidates = torch.randint(vocab, (bs, width), device=device)
                        ids = (candidates[:, 1:, None] + torch.arange(5, device=device)) % vocab
                        q = torch.rand(bs, width-1, 5, device=device).softmax(-1)
                        dense = torch.zeros(bs, width-1, vocab, device=device).scatter_(-1, ids, q)
                        probs = SoftmaxTemp.execute(logits=logits, temperatures=temperatures,
                            rows_per_request=width).view(bs, width, vocab)
                        info = SimpleNamespace(temperatures=temperatures,
                            need_top_k_sampling=False, need_top_p_sampling=False)
                        with torch.random.fork_rng(devices=[0]):
                            torch.cuda.set_rng_state(rng)
                            uniforms = torch.rand(bs, width-1, device=device)
                            final = torch.rand(bs, device=device)
                            torch.cuda.set_rng_state(rng)
                            accepted, bonus, trimmed = accept_sampling(candidates=candidates,
                                target_logits=logits, draft_probs=dense, sampling_info=info,
                                draft_input=None, gamma=width-1, verify_num_draft_tokens=width,
                                block_verification=block)
                            next_uniforms = torch.rand(7, device=device)
                            rng = torch.cuda.get_rng_state()
                        assert not trimmed.any()
                        retrieve = torch.arange(bs*width, device=device).view(bs, width)
                        predict = torch.full((bs*width,), -1, dtype=torch.int32, device=device)
                        index = torch.full((bs, width), -1, dtype=torch.int32, device=device)
                        length = torch.full((bs,), -1, dtype=torch.int32, device=device)
                        chain_speculative_sampling_triton(predict, index, length, candidates,
                            retrieve, None, None, uniforms, final, probs, dense, 1., 1., True,
                            block_verification=block)
                        assert torch.equal(length, accepted)
                        values = dict(candidates=candidates, target=probs, ids=ids, q=q,
                            uniforms=uniforms, final=final, predict=predict, index=index,
                            length=length, bonus=bonus, logits=logits, temperatures=temperatures,
                            next_uniforms=next_uniforms, config=torch.tensor([int(block),
                                int(not block and _should_split_final_sampling(bs, (vocab+4095)//4096, device)),
                                1, seed], dtype=torch.int64))
                        save_file({k: v.cpu().contiguous().clone() for k, v in values.items()}, str(case / f"{version}.safetensors"))
        result = subprocess.run([sys.argv[1], manifest, str(directory)])
    print(f"{count} T chain fixtures, three changed-input iterations each")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
