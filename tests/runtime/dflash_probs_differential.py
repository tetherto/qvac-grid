"""SGLang's filtered verify probabilities; including original compiled retained mass."""
import hashlib
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay")
    parser.add_argument("--fixtures-output", type=Path,
                        help="generate fixtures only, for a separately scheduled native replay")
    args = parser.parse_args()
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
    path = root / "sglang/srt/speculative/dflash_utils.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "296c47d4ba6a769535767ba2aad94c558419583aa8be0f3c85db88457816c3fb"
    sys.path.insert(0, str(root))
    from sglang.srt.speculative import dflash_utils as oracle
    from sglang.srt.layers import sampling_renorm as renorm
    torch.manual_seed(5401)
    # need_k, need_p, sparse, seed, max_k, uniform_k, parameter family
    cases = [(False, True, True, False, None, None, "mixed"),
             (True, False, True, False, None, None, "mixed"),
             (True, False, True, False, 7, 7, "uniform"),
             (True, True, True, True, 7, None, "mixed"),
             (True, True, True, False, 7, None, "mixed"),
             (True, True, False, False, 7, None, "mixed"),
             (True, True, True, False, 1 << 30, None, "mixed"),
             (True, False, True, False, 0, None, "mixed"),
             (True, True, True, True, None, None, "all"),
             (False, False, True, False, None, None, "mixed")]
    if args.fixtures_output:
        args.fixtures_output.mkdir(parents=True, exist_ok=False)
    with (nullcontext(args.fixtures_output) if args.fixtures_output else
          tempfile.TemporaryDirectory(prefix="dflash-probs-")) as temporary:
        directory = Path(temporary)
        count = 0
        for bs, width, vocab in ((1, 2, 97), (8, 8, 4097), (1, 8, 248320)):
            for tp in (1, 2):
                for dtype in (torch.float32, torch.bfloat16):
                    for need_k, need_p, sparse, seed, max_k, uniform_k, family in cases:
                        case = directory / str(count)
                        case.mkdir()
                        count += 1
                        for version in range(2):
                            raw = torch.randn(bs * width, vocab, device="cuda", dtype=dtype) * (version + 1)
                            logits = torch.stack((raw, raw), -1)[..., 0]
                            ks = (torch.arange(bs, device="cuda", dtype=torch.int32) % 7 + 1)
                            if family == "uniform":
                                ks.fill_(7)
                            if family == "all":
                                ks.fill_(1 << 30)
                            temperatures = torch.linspace(.3, 1.7, bs, device="cuda")[:, None]
                            ps = torch.linspace(.2, .95, bs, device="cuda")
                            info = NS(temperatures=temperatures, top_ks=ks, top_ps=ps,
                                      need_top_k_sampling=need_k, need_top_p_sampling=need_p,
                                      sampling_seed=torch.zeros(bs, device="cuda") if seed else None)
                            values = dict(logits=logits, temperatures=temperatures, ks=ks, ps=ps)
                            actual_adjust = oracle._adjust_top_p_for_top_k

                            def record_adjust(selected, full, top_ps):
                                result = actual_adjust(selected, full, top_ps)
                                values.update(selected=selected, full=full, repeated_ps=top_ps, adjusted=result)
                                return result

                            with patch.object(renorm, "get_parallel", return_value=NS(tp_size=tp)), \
                                 patch.object(renorm, "get_exec", return_value=NS(deterministic=NS(enable_deterministic_inference=False))), \
                                 patch.object(oracle, "_adjust_top_p_for_top_k", side_effect=record_adjust):
                                values["expected"] = oracle.build_speculative_verify_target_probs(
                                    next_token_logits=logits, sampling_info=info, draft_token_num=width,
                                    bs=bs, max_top_k=max_k, uniform_top_k_value=uniform_k, use_sparse_topk=sparse)
                                if tp == 1:
                                    expected = values["expected"]
                                    lower, upper = expected.clone(), expected.clone()
                                    spread = torch.zeros((bs, width), device="cuda")
                                    for _ in range(16):
                                        repeated = oracle.build_speculative_verify_target_probs(
                                            next_token_logits=logits, sampling_info=info, draft_token_num=width,
                                            bs=bs, max_top_k=max_k, uniform_top_k_value=uniform_k, use_sparse_topk=sparse)
                                        lower = torch.minimum(lower, repeated)
                                        upper = torch.maximum(upper, repeated)
                                        spread = torch.maximum(spread, (repeated - expected).abs().sum(-1))
                                    values.update(lower=lower, upper=upper, spread=spread)
                            values["config"] = torch.tensor([width, tp, need_k, need_p, sparse, seed,
                                max_k is not None, max_k or 0, uniform_k is not None, uniform_k or 0,
                                "adjusted" in values], dtype=torch.int64)
                            save_file({k: v.cpu().contiguous().clone() for k, v in values.items()},
                                      str(case / f"{version}.safetensors"))
        result = None if args.fixtures_output else subprocess.run([args.replay, manifest, str(directory)])
    print(f"{count} T filtered-probability fixtures, two inputs each; compiled adjustment checked natively")
    return result.returncode if result else 0


if __name__ == "__main__":
    raise SystemExit(main())
