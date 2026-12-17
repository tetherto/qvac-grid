"""SGLang's selector execution at a shared random-input boundary; native graph RNG remains live."""
import ast
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from types import MethodType, SimpleNamespace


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
    import numpy as np
    import torch
    from safetensors.torch import save_file, load_file
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA required")
        return 77
    root = Path(source) / "python/sglang"
    paths = {
        "srt/models/dflash.py": "c7185b4fa1db2a97aa89d1c7df6f2d259c1d18bc8e3e02e906929103960410cc",
        "srt/speculative/dflash_worker_v2.py": "287f8ad21272e22d219b75e51472c98a571bb79029a663ee8a47e3680e02dc10",
        "srt/speculative/dspark_components/dspark_draft.py": "04c13c5eb52b7db15f87e6f45f04784ad710d07c47d9f14bda0227e92f442a24",
        "kernels/ops/speculative/dflash.py": "d9708b44e7b03ad3fcf4a48f69387b1bedfad9565c6c10d5fd4ce8b7ec4adb7d",
        "kernels/ops/sampling/topk.py": "9e5fa0c516f4e4cc8841e71b69208d5dbed557e440911626eb2a25a104a82fa8",
    }
    for name, sha in paths.items():
        if not (root / name).is_file():
            print(f"QVAC_GRID_TEST_SKIPPED: {name} absent")
            return 77
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name
    sys.path.insert(0, str(root.parent))
    from sglang.kernels.ops.speculative.dflash import selector_walk_triton
    from sglang.kernels.ops.sampling.topk import radix_topk
    ns = dict(torch=torch, nn=torch.nn, F=torch.nn.functional,
              get_compiler_backend=lambda: "inductor", _RANK_IDENTICAL_COMPILE_OPTIONS=None,
              _is_npu=False, is_flashinfer_available=lambda: True,
              selector_walk_triton=selector_walk_triton, radix_topk=radix_topk,
              should_apply_lm_head_quant_method=lambda *a: False,
              is_dense_head_weight=lambda w: w is not None and w.ndim == 2,
              get_bf16_gemm_backend=lambda: SimpleNamespace(is_cutedsl=lambda: False, is_gemv=lambda: False))

    def extract(name, functions=(), classes=(), methods=()):
        body = []
        for node in ast.parse((root / name).read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name in functions:
                body.append(node)
            if isinstance(node, ast.ClassDef):
                if node.name in classes:
                    body.append(node)
                for cls, method in methods:
                    if node.name == cls:
                        body.append(next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method))
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *body], type_ignores=[])), name, "exec"), ns)

    extract("srt/models/dflash.py", ("_project_candidate_logits", "candidate_topk", "_score_edges"),
            ("CandidateSelector",), (("DFlash2DraftModel", "compute_candidates"), ("DFlash2DraftModel", "_transform_unary_logits")))
    extract("srt/speculative/dspark_components/dspark_draft.py", ("resolve_greedy_mask",))
    extract("srt/speculative/dflash_worker_v2.py", ("_selector_lattice", "_is_all_greedy"),
            ("_SelectorDraftSampler",), (("DFlashWorkerV2", "_propose_selector_block"),))
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(999)
    cases = []
    with tempfile.TemporaryDirectory(prefix="dflash-selector-") as temporary:
        directory = Path(temporary)
        for hidden, block, topk, rank in ((64, 2, 1, 8), (128, 8, 4, 32), (5120, 8, 16, 256)):
            for enabled in (False, True):
                case = directory / str(len(cases)); case.mkdir()
                cfg = dict(hidden_size=hidden, intermediate_size=hidden, num_hidden_layers=1,
                           num_attention_heads=hidden // 64, num_key_value_heads=1,
                           head_dim=64, vocab_size=257, sampling_enabled=enabled,
                           dflash_config=dict(block_size=block, selector_rank=rank, selector_top_k=topk,
                                              target_layer_ids=[0], output_multiplier=.75,
                                              final_logit_softcapping=1.25))
                (case / "config.json").write_text(json.dumps(cfg))
                cases.append((case, cfg))
                for version, bs in enumerate((1, 8, 3)):
                    for mutation in range(3):
                        rand = lambda *shape: torch.randn(*shape, dtype=torch.bfloat16) * .1
                        values = dict(hidden=rand(bs * block, hidden),
                                      input_ids=torch.randint(0, 257, (bs * block,), dtype=torch.int64),
                                      head=rand(257, hidden),
                                      temperatures=torch.tensor([0., -1., 1e-8, .5, 1., 2., 3., .1])[:bs].view(-1, 1),
                                      top_ks=torch.tensor(([1, 0, -1, 1, 0, 1, 1, 1] if mutation == 1 else
                                                           [2, 1, -1, 16, 1, 4, 2, 1])[:bs]))
                        for name, shape in (("predecessor_codebook", (257, rank)),
                                            ("successor_codebook", (257, rank)),
                                            ("hidden_projection.weight", (rank, hidden))):
                            values["candidate_selector." + name] = rand(*shape)
                        save_file(values, str(case / f"{version}-{mutation}.safetensors"))
        subprocess.run([sys.argv[1], manifest, str(directory)], check=True)
        comparisons = 0
        for case, cfg in cases:
            block, topk = cfg["dflash_config"]["block_size"], cfg["dflash_config"]["selector_top_k"]
            selector = ns["CandidateSelector"](hidden_size=cfg["hidden_size"], vocab_size=257,
                state_rank=cfg["dflash_config"]["selector_rank"], top_k=topk).to(device="cuda", dtype=torch.bfloat16)
            # Preserve the nn.Linear metadata: requires_grad changes ATen's
            # folding of the strided anchor-excluded input even under no_grad.
            assert selector.hidden_projection.weight.requires_grad
            model = SimpleNamespace(candidate_selector=selector, lm_head=None, merge_candidates_fused=False,
                                    draft_config=SimpleNamespace(**cfg["dflash_config"]))
            model.compute_candidates = MethodType(ns["compute_candidates"], model)
            model._transform_unary_logits = MethodType(ns["_transform_unary_logits"], model)
            sampler = ns["_SelectorDraftSampler"](draft_model=model, block_size=block, max_bs=8,
                device="cuda", sampling_enabled=cfg["sampling_enabled"])
            worker = SimpleNamespace(draft_model=model, block_size=block, selector=selector,
                                     _selector_sampling_enabled=cfg["sampling_enabled"], _selector_sample=None)
            walk = selector.sample_path
            for version, bs in enumerate((1, 8, 3)):
                for mutation in range(3):
                    f = load_file(str(case / f"{version}-{mutation}.safetensors"), device="cuda")
                    selector.load_state_dict({k.removeprefix("candidate_selector."): v for k, v in f.items()
                                              if k.startswith("candidate_selector.")})
                    model.lm_head = SimpleNamespace(weight=f["head"], tp_size=1, org_vocab_size=257)
                    info = None if mutation == 0 else SimpleNamespace(temperatures=f["temperatures"],
                        top_ks=f["top_ks"], is_all_greedy=mutation == 1)
                    for mode in (("eager",) if mutation == 0 else ()) + ("worker", "graph", "repeat"):
                        prefix = case / f"{version}-{mutation}-{mode}"

                        def read(name, dtype, shape):
                            return torch.from_numpy(np.fromfile(str(prefix) + "-" + name + ".bin", dtype=dtype).copy()).reshape(shape).cuda()

                        uniforms = read("uniforms", np.float32, (bs, block - 1))
                        assert bool(((uniforms >= 0) & (uniforms < 1)).all())
                        # The sole controlled boundary is the realized random
                        # tensor. Both implementations execute the original walk.
                        def shared_random_walk(**kwargs):
                            kwargs["uniforms"] = uniforms
                            return walk(**kwargs)
                        selector.sample_path = shared_random_walk
                        if mode == "worker":
                            worker._selector_sample = None
                            tokens = ns["_propose_selector_block"](worker,
                                draft_logits_output=SimpleNamespace(hidden_states=f["hidden"]), bs=bs,
                                lm_head=model.lm_head, anchor_token_ids=f["input_ids"].view(bs, block)[:, 0], sampling_info=info)
                            sparse = worker._selector_sample
                            expected_t = torch.ones(bs, device="cuda") if info is None or not cfg["sampling_enabled"] else info.temperatures.view(-1).float().clamp_min(1e-5)
                            expected_g = torch.ones(bs, device="cuda", dtype=torch.bool) if not cfg["sampling_enabled"] else ns["resolve_greedy_mask"](bs=bs, sampling_info=info, device="cuda")
                        else:
                            sampler.stage_sampling_params(bs=bs, sampling_info=info)
                            if mode == "eager":
                                sampler(f["hidden"], f["input_ids"])
                            else:
                                # Match capture mode too: vendor GEMMs may pick
                                # different reductions under CUDA graph capture.
                                torch.cuda.synchronize()
                                stream = torch.cuda.Stream()
                                with torch.cuda.stream(stream):
                                    sampler(f["hidden"], f["input_ids"])
                                    graph = torch.cuda.CUDAGraph()
                                    with torch.cuda.graph(graph, stream=stream):
                                        sampler(f["hidden"], f["input_ids"])
                                    graph.replay()
                                torch.cuda.current_stream().wait_stream(stream)
                            tokens = sampler.out[:bs * (block - 1)].view(bs, block - 1)
                            sparse = (sampler.candidate_out[:bs], sampler.q_out[:bs])
                            expected_t, expected_g = sampler.temperatures[:bs], sampler.greedy_mask[:bs]
                        expected = {"tokens": (tokens, np.int64), "temperatures": (expected_t, np.float32),
                                    "greedy": (expected_g, np.bool_)}
                        if sparse is not None:
                            expected.update(candidates=(sparse[0], np.int64), q=(sparse[1], np.float32))
                        else:
                            assert not Path(str(prefix) + "-q.bin").exists()
                        for name, (value, dtype) in expected.items():
                            got = read(name, dtype, tuple(value.shape))
                            if not torch.equal(got, value):
                                h = f["hidden"].view(bs, block, -1)[:, 1:]
                                anchors = f["input_ids"].view(bs, block)[:, 0]
                                cand, scores = ns["_selector_lattice"](model, h, anchors)
                                _, unary = model.compute_candidates(h.reshape(-1, h.shape[-1]))
                                eager_scores = ns["_score_edges"]._torchdynamo_orig_callable(
                                    predecessor_table=selector.predecessor_codebook,
                                    successor_table=selector.successor_codebook,
                                    candidate_ids=cand, unary_logits=unary.view(bs, block - 1, -1),
                                    hidden=selector.hidden_projection(h), anchor_token_ids=anchors, top_k=topk)
                                native_scores = read("scores", np.float32, tuple(scores.shape))
                                projected = selector.hidden_projection(h).float()
                                native_projected = read("projected", np.float32, tuple(projected.shape))
                                native_unary = read("unary", np.float32, (bs, block - 1, topk))
                                receipt = Path(tempfile.mkdtemp(prefix="dflash-selector-failure-"))
                                shutil.copytree(case, receipt, dirs_exist_ok=True)
                                raise AssertionError((case.name, version, mutation, mode, name,
                                    float((got.float() - value.float()).abs().max()),
                                    "score max diff", float((native_scores - scores).abs().max()),
                                    "eager score max diff", float((native_scores - eager_scores).abs().max()),
                                    "unary max diff", float((native_unary.flatten() - unary.flatten()).abs().max()),
                                    "projection max diff", float((native_projected - projected).abs().max()), str(receipt)))
                        comparisons += 1
        print(f"{comparisons} T selector executions exact; eager/graph/replay, live RNG, buffer identity and sparse-q lifetime")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
