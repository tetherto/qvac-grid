"""GPU component runner. The caller owns the any:N GPU claim and affinity."""
import os
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        python = str(Path(venv) / "bin/python")
        os.execv(python, [python, *sys.argv])
    binary, world = sys.argv[1], int(sys.argv[2])
    options = sys.argv[3:]
    # --model DIR --manifest FILE select another Qwen VL checkpoint and its
    # package (default: the Qwen3.5 variables); --nccl reduces the native TP
    # group over NCCL, as runtimes without the package custom all-reduce do.
    def option(name, variable):
        return options[options.index(name) + 1] if name in options else os.environ.get(variable)
    model = option("--model", "QVAC_GRID_TEST_QWEN3_5_MODEL")
    package = option("--manifest", "QVAC_GRID_TEST_QWEN3_5_MANIFEST")
    if not os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE") or not model or not package:
        print("QVAC_GRID_TEST_SKIPPED: upstream source, Qwen checkpoint and manifest required")
        return
    import torch
    if torch.cuda.device_count() < world:
        print(f"QVAC_GRID_TEST_SKIPPED: {world} claimed H100 GPUs required")
        return
    root = (Path(os.environ.get("QVAC_GRID_MM_EVIDENCE_DIR", os.environ["TMPDIR"])) /
            f"vision-{Path(model).name}-tp{world}")
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_DISABLE_PTX_JIT="1", PYTHONDONTWRITEBYTECODE="1", QVAC_GRID_VISION_MODEL=model)
    env["QVAC_GRID_TRITON_COMPILE_CACHE_DIR"] = str(root / "native-triton")
    env["XDG_CACHE_HOME"] = str(root / "xdg-cache")
    for variable, subdir in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")]:
        env[variable] = str(root / subdir)
    reference = Path(__file__).with_name("vision_gpu_reference.py")
    if "--reuse-reference" in options:
        manifest = json.loads((root / "reference.json").read_text())
        assert manifest["pin"] == SGLANG_COMMIT and manifest["tp"] == world
        assert manifest["backend"] == "fa3" and manifest["vit_graph"] is False
        assert manifest["config_sha256"] == hashlib.sha256(Path(model, "config.json").read_bytes()).hexdigest()
        for rank in range(world):
            assert (root / f"rank{rank}.safetensors").is_file()
    else:
        with (root / "reference.log").open("w") as log:
            subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={world}",
                str(reference), str(root)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    unique_id = torch.cuda.nccl.unique_id().hex()
    children, logs = [], []
    try:
        for rank in range(world):
            child_env = dict(env, QVAC_GRID_TP_RANK=str(rank), QVAC_GRID_TP_WORLD_SIZE=str(world), QVAC_GRID_NCCL_UNIQUE_ID=unique_id)
            log = (root / f"native-rank{rank}.log").open("w"); logs.append(log)
            children.append(subprocess.Popen([binary, "--gpu", model, str(root), package, str(rank)] +
                (["--nccl"] if "--nccl" in options else []),
                env=child_env, stdout=log, stderr=subprocess.STDOUT))
        for child in children:
            assert child.wait(timeout=1200) == 0, f"native component failed; see {root}"
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        for log in logs:
            log.close()
    print(f"PASS pinned processor/patch/block/merger/tower TP{world}; raw {root}")


if __name__ == "__main__":
    main()
