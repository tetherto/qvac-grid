"""Real filesystem cgroup fixtures replayed through unchanged upstream and native code.

Only psutil's host MemAvailable sample and fixture proc/sysfs roots are injected.
The hierarchy walk, reclaim/protection and hugetlb algorithms run unchanged.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

FILES = {
    "host_memory.py": "f0d25ed81e4d474279cf06cffb98d581799811b777cf9ffdc81474efa53d675b",
    "storage/mmap/mmap_allocator.py": "b42975bef41ed22cb52bcc82de4752ca332096feb07e45fbfc790d40d625de26",
}


def main():
    root, scratch = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE"), os.environ.get("TMPDIR")
    if not root or not scratch or any(not (Path(root) / "python/sglang/srt/mem_cache" / f).is_file() for f in FILES):
        print("QVAC_GRID_TEST_SKIPPED: T source and workspace TMPDIR required")
        return 77
    texts = {}
    for f, digest in FILES.items():
        texts[f] = (Path(root) / "python/sglang/srt/mem_cache" / f).read_bytes()
        assert hashlib.sha256(texts[f]).hexdigest() == digest, f
    logger = logging.getLogger("memory-test")
    logger.disabled = True
    available = 2**39
    ns = dict(psutil=NS(virtual_memory=lambda: NS(available=available)))
    nodes = [n for n in ast.parse(texts["host_memory.py"]).body
             if not isinstance(n, ast.Import) or not any(a.name == "psutil" for a in n.names)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "host_memory.py", "exec"), ns)
    ns["logger"] = logger
    original = ns["_cgroup_memory_headroom"]
    page = 2**21
    mmap_ns = dict(os=os, _libc=True, hugepage_size_requested=lambda: page,
                   hugepage_mode=lambda _: "prefer", HUGEPAGE_MODE_OFF="off", logger=logger)
    nodes = [n for n in ast.parse(texts["storage/mmap/mmap_allocator.py"]).body
             if getattr(n, "name", None) in {"_hugetlb_count", "hugetlb_pool_free_bytes"}]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "mmap_allocator.py", "exec"), mmap_ns)
    rng = random.Random(99961)
    operations, expected, coverage = [], [], Counter()

    def write(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(text))

    def outcome(fn):
        try:
            return dict(result=fn())
        except (ValueError, KeyError):
            return dict(error="value")
        except (RuntimeError, OSError):
            return dict(error="runtime")

    def escaped(path):
        return str(path).replace("\\", "\\134").replace(" ", "\\040").replace("\t", "\\011")

    with tempfile.TemporaryDirectory(prefix="hicache-headroom-", dir=scratch) as tmp:
        for i in range(240):
            base = Path(tmp) / str(i)
            proc, mount, sysfs = base / "proc", base / "cgroup space", base / "hugepages"
            leaf = mount / "parent" / "leaf"
            leaf.mkdir(parents=True)
            available = rng.randrange(1, 2**30) * 1024
            write(proc / "meminfo", f"MemTotal: 123456 kB\nMemAvailable: {available // 1024} kB\n")
            v2 = i % 2 == 0
            namespace = i % 3 == 0
            mount_root = "/namespace" if namespace else "/"
            membership = "/parent/leaf" if namespace or i % 5 else "/parent/./leaf/"
            write(proc / "self/cgroup", f"0::{membership}\n" if v2 else f"7:cpu,memory,hugetlb:{membership}\n")
            write(proc / "self/mountinfo", f"31 20 0:4 {mount_root} {escaped(mount)} rw - "
                  + ("cgroup2 cgroup rw\n" if v2 else "cgroup cgroup rw,memory,hugetlb\n"))
            for directory in [mount, mount / "parent", leaf]:
                usage = rng.randrange(2**39)
                limit = rng.choice(["max", rng.randrange(2**40)]) if v2 else rng.choice([9223372036854771712, rng.randrange(2**40)])
                write(directory / ("memory.current" if v2 else "memory.usage_in_bytes"), usage)
                write(directory / ("memory.max" if v2 else "memory.limit_in_bytes"), limit)
                if v2:
                    write(directory / "memory.high", rng.choice(["max", rng.randrange(2**40)]))
                    write(directory / "memory.min", rng.choice(["max", 0, rng.randrange(2**38)]))
                prefix = "" if v2 else "total_"
                write(directory / "memory.stat", f"{prefix}active_file {rng.randrange(2**38)}\n"
                      f"{prefix}inactive_file {rng.randrange(2**38)}\nshmem {rng.randrange(2**38)}\n")
                write(directory / ("hugetlb.2MB.max" if v2 else "hugetlb.2MB.limit_in_bytes"),
                      rng.choice(["max", rng.randrange(2**38)]) if v2 else rng.randrange(2**38))
                write(directory / ("hugetlb.2MB.current" if v2 else "hugetlb.2MB.usage_in_bytes"), rng.randrange(2**37))
            sibling = mount / "parent" / "sibling"
            write(sibling / "memory.min", rng.choice(["max", rng.randrange(2**38)]))
            write(sibling / "memory.current", rng.randrange(2**38))
            write(sysfs / "hugepages-2048kB/free_hugepages", rng.randrange(100000))
            write(sysfs / "hugepages-2048kB/resv_hugepages", rng.randrange(50000))
            mutation = i % 20
            if mutation == 1:
                (sibling / "memory.current").unlink()  # unknown protection: no page-cache credit
            elif mutation == 2:
                write(sibling / "memory.min", "invalid")
            elif mutation == 3:
                write(leaf / ("memory.max" if v2 else "memory.limit_in_bytes"), 2**38)
                (leaf / ("memory.current" if v2 else "memory.usage_in_bytes")).unlink()
            elif mutation == 4:
                write(proc / "self/cgroup", "0::/missing\n" if v2 else "7:memory,hugetlb:/missing\n")
            elif mutation == 5:
                (proc / "self/cgroup").unlink()
            elif mutation == 6:
                write(leaf / ("memory.max" if v2 else "memory.limit_in_bytes"), "bad")
            elif mutation == 7:
                write(proc / "self/cgroup", "0::/parent/../leaf\n" if v2 else "7:memory,hugetlb:/parent/../leaf\n")
            elif mutation == 8:
                write(sysfs / "hugepages-2048kB/resv_hugepages", "bad")
            elif mutation == 9:
                (sysfs / "hugepages-2048kB/free_hugepages").unlink()
            elif mutation == 10:
                write(leaf / ("hugetlb.2MB.max" if v2 else "hugetlb.2MB.limit_in_bytes"), 2**35)
                (leaf / ("hugetlb.2MB.current" if v2 else "hugetlb.2MB.usage_in_bytes")).unlink()
            elif mutation == 11:
                # Multiple mounts: nonexistent mount must not mask a valid one.
                with (proc / "self/mountinfo").open("a") as f:
                    f.write(f"32 20 0:5 / {escaped(base / 'missing')} rw - cgroup2 cgroup rw\n")
            elif mutation == 12:
                (proc / "self/mountinfo").unlink()
            elif mutation == 13:
                # Child's min protects it only when reclaiming its parent.
                write(leaf / "memory.min", "max")
            elif mutation == 14:
                write(proc / "self/cgroup", "2:cpu:/somewhere\n")
            elif mutation == 15:
                # stat failure on a child disables page-cache credit.
                (mount / "parent" / "dangling").symlink_to(base / "absent")
            elif mutation == 16:
                # A subtree mount with a host-absolute membership.
                write(proc / "self/mountinfo", f"31 20 0:4 /namespace {escaped(mount)} rw - "
                      + ("cgroup2 cgroup rw\n" if v2 else "cgroup cgroup rw,memory,hugetlb\n"))
                write(proc / "self/cgroup", "0::/namespace/parent/leaf\n" if v2 else
                      "7:cpu,memory,hugetlb:/namespace/parent/leaf\n")
            elif mutation == 17:
                write(leaf / ("memory.max" if v2 else "memory.limit_in_bytes"), 2**38)
                (leaf / "memory.stat").unlink()
            elif mutation == 18:
                # Non-controller directories do not protect their descendants.
                (sibling / "memory.min").unlink()
            elif mutation == 19:
                write(sysfs / "hugepages-2048kB/free_hugepages", 3)
                write(sysfs / "hugepages-2048kB/resv_hugepages", 5)
            ns["_cgroup_memory_headroom"] = lambda: original(proc)
            mmap_ns["_HUGEPAGE_SYSFS_DIR"] = str(sysfs)
            mmap_ns["cgroup_hugetlb_headroom_bytes"] = lambda size: ns["cgroup_hugetlb_headroom_bytes"](size, proc)
            checks = [("memory", False, lambda: original(proc)),
                      ("available", False, lambda: ns["available_host_memory_bytes"]()),
                      ("available", True, lambda: ns["available_host_memory_bytes"](allow_cgroup_fallback=True)),
                      ("hugetlb", False, lambda: ns["cgroup_hugetlb_headroom_bytes"](page, proc)),
                      ("free", False, mmap_ns["hugetlb_pool_free_bytes"])]
            for method, fallback, call in checks:
                operations.append(dict(kind="discovery", root=str(proc), sysfs=str(sysfs), method=method,
                                       fallback=fallback, page=page))
                expected.append(outcome(call))
                coverage[method] += 1
                coverage[expected[-1].get("error", "value_or_unlimited")] += 1
        replay = subprocess.run([sys.argv[1]], input="".join(json.dumps(op) + "\n" for op in operations),
                                text=True, capture_output=True, check=True)
        actual = [json.loads(line) for line in replay.stdout.splitlines()]
        assert len(actual) == len(expected), replay.stderr
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert a == e, (i, operations[i], a, e, replay.stderr[-2000:])
    print(json.dumps(dict(cases=len(actual), coverage=coverage), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
