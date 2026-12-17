"""HiCache `file` storage scenarios against upstream's unchanged backend modules.

HiCacheFile, LRUFileEvictor, MetadataCache and StorageBackendFactory are imported
from the reference environment (hash-checked) and driven on real directories
next to the native backend. Each operation compares its result, the full
directory listing (names, sizes, SHA-256) and the evictor state.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

MODULES = {
    "sglang.srt.mem_cache.hicache_storage": ("mem_cache/hicache_storage.py",
        "ad8d92aa8bd6a8352293b77b4bce63b79d0d06889cb90024677c32e644b7a8ad"),
    "sglang.srt.mem_cache.storage.file.lru_file_evictor": ("mem_cache/storage/file/lru_file_evictor.py",
        "781c9ea53321324e1c241f4eb76cabad1a44099649a0a01d41d82ac3f89ec45e"),
    "sglang.srt.mem_cache.storage.backend_factory": ("mem_cache/storage/backend_factory.py",
        "ed06961d05c9e72cb8c6ee1e84ae45a56df39d801b26ae26c95ed81c5c1f13d1"),
    "sglang.srt.utils.common": ("utils/common.py",
        "9cfef91fce8c13bce1e42a32337320e3c05e26edbf486f1e192021f7837ed4f5"),
}
FILE_ENV = ["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR", "SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE",
            "SGLANG_HICACHE_FILE_BACKEND_EVICTION_RATIO", "SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE",
            "SGLANG_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE", "SGLANG_HICACHE_FILE_BACKEND_METADATA_TTL",
            "SGLANG_TEST_HICACHE_BACKEND_RANDOM_DELAY", "SGLANG_TEST_HICACHE_BACKEND_RANDOM_FAILURE"]


def listing(directory):
    rows = []
    for name in os.listdir(directory):
        data = Path(directory, name).read_bytes()
        rows.append([name, len(data), hashlib.sha256(data).hexdigest()])
    return sorted(rows)


class BytePool:
    def __init__(self, torch, page, dcp, nbytes, seed):
        self.torch, self.page_size, self.dcp_size, self.nbytes, self.seed = torch, page, dcp, nbytes, seed
        self.pages = {}

    def bytes(self, index):
        if index in self.pages:
            return self.pages[index]
        return bytes((index * 131 + i * 7 + len(self.seed)) & 255 for i in range(self.nbytes))

    def get_dummy_flat_data_page(self):
        return self.torch.zeros(self.nbytes, dtype=self.torch.uint8)

    def get_data_page(self, index, flat=True):
        return self.torch.tensor(list(self.bytes(int(index))), dtype=self.torch.uint8)

    def set_from_flat_data_page(self, index, data):
        self.pages[int(index)] = data.view(self.torch.uint8).contiguous().numpy().tobytes()


def run_t(scenario, mods, torch):
    hs, bf = mods["sglang.srt.mem_cache.hicache_storage"], mods["sglang.srt.mem_cache.storage.backend_factory"]
    directory = scenario["dir"]
    for var in FILE_ENV:
        os.environ.pop(var, None)
    if scenario["env_dir"]:
        os.environ["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"] = directory
    c = scenario["config"]
    try:
        config = hs.HiCacheStorageConfig(
            tp_rank=c["tp_rank"], tp_size=c["tp_size"], pp_rank=c["pp_rank"], pp_size=c["pp_size"],
            attn_cp_rank=c["attn_cp_rank"], attn_cp_size=c["attn_cp_size"],
            is_mla_model=c["is_mla_model"], enable_storage_metrics=False, is_page_first_layout=True,
            model_name=c["model_name"], extra_config=c["extra_config"], dcp_size=c["dcp_size"],
            dcp_rank=c["dcp_rank"], logical_page_size=c["logical_page_size"],
            rank_replicated=c["rank_replicated"])
        backend = bf.StorageBackendFactory.create_backend(scenario["backend"], config, None)
    except ValueError as exc:
        return {"error": str(exc)}
    pools = {}
    for p in scenario["pools"]:
        pools[p["name"]] = BytePool(torch, p["page"], p["dcp"], p["bytes"], p["name"])
        backend.register_mem_host_pool_v2(pools[p["name"]], p["name"])
    ev = backend._evictor

    def evictor():
        return [ev.enabled, ev.max_size_bytes, ev.min_free_bytes, ev.eviction_ratio, ev._total_bytes,
                [[k, v] for k, v in ev._lru.items()]]

    def transfers(op):
        return [hs.PoolTransfer(name=t["name"], keys=t["keys"], hit_policy=hs.PoolHitPolicy(t["policy"]),
                                host_indices=None if t["host"] is None else torch.tensor(t["host"], dtype=torch.int64))
                for t in op["transfers"]]

    out = {"config": [backend.config_suffix, backend.tp_config_suffix, backend.enable_metadata_cache], "ops": []}
    for op in scenario["ops"]:
        kind = op["op"]
        try:
            if kind == "set":
                value = torch.tensor([(op["fill"] + i) & 255 for i in range(op["size"])], dtype=torch.uint8)
                result = backend.set(op["key"], value)
            elif kind == "get":
                target = torch.zeros(op["size"], dtype=torch.uint8)
                got = backend.get(op["key"], target)
                result = None if got is None else hashlib.sha256(got.numpy().tobytes()).hexdigest()
            elif kind == "exists":
                result = backend.exists(op["key"])
            elif kind == "batch_exists":
                result = backend.batch_exists(op["keys"])
            elif kind == "exists_v2":
                r = backend.batch_exists_v2(op["keys"], transfers(op))
                result = [r.kv_hit_pages, sorted([str(k), v] for k, v in r.extra_pool_hit_pages.items()),
                          list(r.restorable_prefix_pages)]
            elif kind in ("get_v2", "set_v2"):
                fn = backend.batch_get_v2 if kind == "get_v2" else backend.batch_set_v2
                result = sorted([str(k), v] for k, v in fn(transfers(op)).items())
            elif kind == "clear":
                result = backend.clear()
            elif kind in ("truncate", "unlink"):
                existing = sorted(n for n in os.listdir(directory) if n.endswith(".bin"))
                result = None
                if existing:
                    path = os.path.join(directory, existing[op["pick"] % len(existing)])
                    os.truncate(path, op["size"]) if kind == "truncate" else os.remove(path)
            elif kind == "pool":
                result = [[i, hashlib.sha256(d).hexdigest()] for i, d in sorted(pools[op["name"]].pages.items())]
        except ValueError as exc:
            result = {"error": str(exc)}
        except KeyError:
            result = {"error": "KeyError"}
        out["ops"].append([result, listing(directory), evictor()])
    return out


def scenarios(rng, scratch):
    keys = [f"k{i}" for i in range(8)] + ["k3.mamba", "k5.swa"]
    sizes = [0, 64, 100, 256, 1500, 4096]
    configs = [
        dict(tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=False,
             model_name="org/Model-A", dcp_size=1, dcp_rank=0, logical_page_size=None, rank_replicated=None),
        dict(tp_rank=1, tp_size=2, pp_rank=1, pp_size=2, attn_cp_rank=0, attn_cp_size=1, is_mla_model=False,
             model_name="m", dcp_size=1, dcp_rank=0, logical_page_size=None, rank_replicated=None),
        dict(tp_rank=0, tp_size=2, pp_rank=0, pp_size=1, attn_cp_rank=1, attn_cp_size=2, is_mla_model=True,
             model_name="a/b/c", dcp_size=1, dcp_rank=0, logical_page_size=None, rank_replicated=None),
        dict(tp_rank=1, tp_size=2, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=True,
             model_name=None, dcp_size=1, dcp_rank=0, logical_page_size=None, rank_replicated=None),
        dict(tp_rank=0, tp_size=2, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=True,
             model_name="x", dcp_size=1, dcp_rank=0, logical_page_size=None, rank_replicated=False),
        dict(tp_rank=3, tp_size=4, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=True,
             model_name="d", dcp_size=2, dcp_rank=1, logical_page_size=64, rank_replicated=None),
        dict(tp_rank=1, tp_size=4, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=True,
             model_name="d", dcp_size=2, dcp_rank=1, logical_page_size=64, rank_replicated=None),
    ]
    bad = [dict(configs[5], tp_rank=2), dict(configs[5], logical_page_size=63),
           dict(configs[5], is_mla_model=False), dict(configs[0], dcp_size=0)]
    max_sizes = [None, "3k", "4Ki", 5000, 2500.7, "1.5Ki", "abc", True, "1_000", " 2k ", "-5", 10**15,
                 "6k", "8Ki", 7000, "5.5k"]
    ratios = [None, 0.5, "0.75", 2, "x", 0.1]
    min_frees = [None, "0", "1k", "1000T"]
    metadata = [None, True, 1, "yes", 0, ""]
    out = []
    for trial in range(160):
        name = f"s{trial}"
        config = dict(rng.choice(configs) if trial >= 8 else (bad[trial] if trial < len(bad) else configs[0]))
        extra = {}
        env_dir = trial % 9 == 4
        if not env_dir:
            extra["file_storage_path"] = "@DIR@"
        if rng.random() < 0.5:
            extra["max_size"] = rng.choice(max_sizes)
            extra["eviction_ratio"] = rng.choice(ratios)
        if rng.random() < 0.3:
            extra["min_free_space"] = rng.choice(min_frees)
        if rng.random() < 0.4:
            extra["enable_metadata_cache"] = rng.choice(metadata)
            extra["metadata_ttl"] = rng.choice([None, -1, 1000, "-1"])
        config["extra_config"] = {k: v for k, v in extra.items()}
        backend = "file" if trial % 23 else rng.choice(["file", "nope", "File"])
        pools = [dict(name="kv", page=4, dcp=1, bytes=256), dict(name="mamba", page=1, dcp=1, bytes=64),
                 dict(name="swa", page=4, dcp=1, bytes=128), dict(name="logical", page=4, dcp=1, bytes=0),
                 dict(name="dcp", page=2, dcp=2, bytes=32)]
        prepop = []
        if rng.random() < 0.3:
            suffix = "_" + (config["model_name"] or "").replace("/", "-")
            for i in range(rng.randrange(1, 5)):
                stem = rng.choice(keys) + rng.choice([suffix, suffix + f"_{config['tp_rank']}_{config['tp_size']}", "_other"])
                prepop.append([stem + ".bin", rng.choice(sizes), 1_700_000_000 + 10 * i])
        ops = []
        written, written_pages = {}, []
        for _ in range(rng.randrange(12, 48)):
            kind = rng.choice(["set"] * 5 + ["get"] * 4 + ["exists", "batch_exists", "exists_v2", "exists_v2",
                              "set_v2", "set_v2", "get_v2", "get_v2", "pool", "clear", "truncate", "unlink"])
            if kind == "set":
                key, size = rng.choice(keys), rng.choice(sizes)
                written[key] = size
                ops.append(dict(op=kind, key=key, size=size, fill=rng.randrange(256)))
            elif kind == "get":
                key = rng.choice(list(written) if written and rng.random() < 0.75 else keys)
                size = written[key] if key in written and rng.random() < 0.85 else rng.choice(sizes)
                ops.append(dict(op=kind, key=key, size=size))
            elif kind == "exists":
                ops.append(dict(op=kind, key=rng.choice(keys)))
            elif kind == "batch_exists":
                ops.append(dict(op=kind, keys=rng.sample(keys[:8], rng.randrange(0, 6))))
            elif kind in ("exists_v2", "set_v2", "get_v2"):
                page_keys = [f"h{i}" for i in range(rng.randrange(0, 6))]
                if rng.random() < 0.3:
                    page_keys = page_keys[rng.randrange(0, 2):]
                transfers = []
                for _ in range(rng.randrange(0 if kind == "exists_v2" else 1, 4)):
                    ghost = kind != "exists_v2" and rng.random() < 0.05
                    pool = (dict(name="ghost", page=1, dcp=1, bytes=8) if ghost else
                            pools[0] if not transfers and kind != "exists_v2" and rng.random() < 0.7 else rng.choice(pools))
                    tkeys = page_keys if kind != "exists_v2" or rng.random() < 0.5 else page_keys[-rng.randrange(1, 3):]
                    span = pool["page"] * pool["dcp"]
                    host = [rng.randrange(0, 50) * span + j for _ in tkeys for j in range(span)]
                    if rng.random() < 0.1:
                        host = host[:-1] if host else None
                    policy = rng.choice(["all_pages", "trailing_pages"] * 6 + ["block_groups"] * (kind == "exists_v2"))
                    transfers.append(dict(name=pool["name"], keys=tkeys if rng.random() < 0.95 else None,
                                          policy=policy, host=host))
                if kind == "set_v2" and transfers and transfers[0]["name"] == "kv":
                    # Later queries name what was written.
                    written_pages.append(page_keys)
                if kind == "exists_v2" and written_pages and rng.random() < 0.7:
                    page_keys = rng.choice(written_pages) + [f"h{rng.randrange(9)}"] * rng.randrange(2)
                    for t in transfers:
                        t["keys"] = page_keys if t["policy"] == "all_pages" else page_keys[-2:]
                ops.append(dict(op=kind, keys=page_keys, transfers=transfers))
            elif kind == "pool":
                ops.append(dict(op=kind, name=rng.choice(pools)["name"]))
            elif kind == "clear":
                ops.append(dict(op=kind))
            else:
                ops.append(dict(op=kind, pick=rng.randrange(1000), size=rng.randrange(0, 50)))
        out.append(dict(name=name, backend=backend, config=config, env_dir=env_dir, pools=pools,
                        prepop=prepop, ops=ops))
    return out


def materialize(scenario, directory):
    """Fix per-side paths and pick existing files for truncate/unlink."""
    s = json.loads(json.dumps(scenario).replace("@DIR@", str(directory)))
    s["dir"] = str(directory)
    directory.mkdir(parents=True)
    for name, size, mtime in s["prepop"]:
        path = directory / name
        path.write_bytes(bytes((i * 3) & 255 for i in range(size)))
        os.utime(path, (mtime, mtime))
    return s


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    scratch = os.environ.get("TMPDIR")
    if not root or not scratch:
        print("QVAC_GRID_TEST_SKIPPED: T source and a workspace TMPDIR are required")
        return 77
    try:
        import torch
        mods = {name: importlib.import_module(name) for name in MODULES}
    except ImportError as exc:
        print(f"QVAC_GRID_TEST_SKIPPED: T environment missing: {exc}")
        return 77
    base = Path(root) / "python/sglang/srt"
    for name, (rel, digest) in MODULES.items():
        path = Path(mods[name].__file__).resolve()
        if path != (base / rel).resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise AssertionError(f"T module {name} is not the hash-checked source: {path}")
    work = Path(scratch) / f"hicache_storage_diff_{os.getpid()}"
    shutil.rmtree(work, ignore_errors=True)
    rng = random.Random(20261119)
    cases = scenarios(rng, work)
    ops = files = 0
    try:
        for i, scenario in enumerate(cases):
            expected = run_t(materialize(scenario, work / f"t{i}"), mods, torch)
            n_scenario = materialize(scenario, work / f"n{i}")
            run = subprocess.run([sys.argv[1]], input=json.dumps(n_scenario) + "\n", text=True,
                                 capture_output=True, check=True)
            got = json.loads(run.stdout)
            for row in got.get("ops", []):
                row[1] = sorted(row[1])
            ops += len(got.get("ops", []))
            files += sum(len(row[1]) for row in got.get("ops", []))
            assert got == expected, (scenario["name"], json.dumps(diff(got, expected))[:3000],
                                     run.stderr[-2000:])
    finally:
        for var in FILE_ENV:
            os.environ.pop(var, None)
        shutil.rmtree(work, ignore_errors=True)
    print(f"HiCache file storage: {len(cases)} T scenarios, {ops} operations, {files} file states")
    return 0


def diff(got, want):
    if isinstance(got, dict) and isinstance(want, dict):
        return {k: diff(got.get(k), want.get(k)) for k in set(got) | set(want) if got.get(k) != want.get(k)}
    if isinstance(got, list) and isinstance(want, list) and len(got) == len(want):
        return [[i, diff(a, b)] for i, (a, b) in enumerate(zip(got, want)) if a != b][:3]
    return {"native": got, "t": want}


if __name__ == "__main__":
    sys.exit(main())
