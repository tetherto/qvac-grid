#!/usr/bin/env python3
"""Execute pinned SchedulePolicy with CPU cache doubles; compare native orders."""
import ast
from collections import Counter
from enum import Enum
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import *
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


class Tree:
    disable = False

    @classmethod
    def create_simulated(cls):
        return cls()

    def reset(self):
        self.keys = []

    def match_prefix(self, params):
        key = params.key
        best = 0
        for other in self.keys:
            if (key.extra_key, key.cache_salt) != (other.extra_key, other.cache_salt):
                continue
            common = 0
            for a, b in zip(key.token_ids, other.token_ids):
                if a != b:
                    break
                common += 1
            best = max(best, common)
        return NS(device_prefix_len=best)

    def insert(self, params):
        self.keys.append(params.key)

    def supports_fast_match_prefix(self):
        return False

    def dfs_weight_order(self, nodes):
        return list(reversed(range(len(nodes))))


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    path = "python/sglang/srt/managers/schedule_policy.py"
    source = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{path}"])
    tree = ast.parse(source)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and
               n.name in {"CacheAwarePolicy", "CacheAgnosticPolicy", "SchedulePolicy"}]
    flag = NS(get=lambda: False)
    ns = dict(globals(), Req=object, ScheduleBatch=object, BasePrefixCache=Tree,
              RadixCache=Tree, RadixKey=NS, MatchPrefixParams=NS, InsertParams=NS,
              torch=NS(empty=lambda *a, **k: None, bool=bool),
              envs=NS(SGLANG_RADIX_FORCE_MISS=flag,
                      SGLANG_ENABLE_WAITING_PREFIX_REFRESH=flag,
                      SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX=NS(get=lambda: 0)),
              match_kv_cache=lambda *a: None,
              WAITING_QUEUE_PREFIX_MATCH_MAX=128,
              IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD=32,
              IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD=32,
              _ROUTING_KEY_POLICY_DEBUG_LOG=False)
    exec(compile(ast.Module(body=classes, type_ignores=[]), path, "exec"), ns)
    rng = random.Random(104729)
    inputs, expected, labels = [], [], []
    for name in ("fcfs", "lof", "random", "routing-key", "lpm", "hrrn", "dfs-weight", "priority"):
        for trial in range(80):
            count = (0, 1, 2, 31, 32, 127, 128, 129)[trial % 8]
            seed = rng.choice((0, 1, 42, 2**32 + 7, 2**64 - 1))
            enabled = name in ("fcfs", "lof") and trial % 3 != 0
            low = bool(trial % 2)
            processed = rng.randrange(200)
            running_count = trial % 5
            header = f"{name} {int(enabled)} {int(low)} {seed} {processed} {count} {running_count}\n"
            rows, reqs = [], []
            for i in range(count + running_count):
                rid = f"r{i:03}"
                route, extra = rng.choice(("-", "a", "b", "c")), rng.choice(("-", "x"))
                length = rng.choice((1, 31, 32, 33, 64, 100))
                output, matched = rng.randrange(1, 100), rng.choice((0, 1, 31, 32, 33, length))
                prio, arrival, stamp, token = rng.randrange(-3, 4), rng.randrange(200), rng.randrange(5), rng.randrange(3)
                device = rng.choice((matched, max(matched, 33), max(matched, 64)))
                rows.append(f"{rid} {route} {extra} {length} {output} {matched} {prio} {arrival} {stamp} {token} {device}\n")
                reqs.append(NS(rid=rid, routing_key="" if route == "-" else route,
                               extra_key="" if extra == "-" else extra, cache_salt=None,
                               origin_input_ids=[token]*length, output_ids=[], prefix_len=device,
                               num_matched_prefix_tokens=matched, priority=prio,
                               arrival_processed_tokens=arrival, last_node=token,
                               sampling_params=NS(max_new_tokens=output),
                               time_stats=NS(wait_queue_entry_time=stamp)))
            inputs.append(header + "".join(rows))
            labels.append((name, trial))
            try:
                policy = ns["SchedulePolicy"](name, Tree(), False, enabled, low)
            except ValueError:
                expected.append("rejected")
                continue
            random.seed(seed)
            waiting = policy.calc_priority(reqs[:count], NS(reqs=reqs[count:]), processed)
            expected.append(" ".join(r.rid for r in waiting))
    cache_path = "python/sglang/srt/mem_cache/base_prefix_cache.py"
    cache_source = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{cache_path}"])
    dfs = next(n for n in ast.parse(cache_source).body
               if isinstance(n, ast.FunctionDef) and n.name == "_dfs_weight_order")
    exec(compile(ast.Module(body=[dfs], type_ignores=[]), cache_path, "exec"), ns)

    class Node:
        def __init__(self):
            self.children = {}

    for trial in range(100):
        root_node = Node()
        keys = [[rng.randrange(4) for _ in range(rng.randrange(1, 10))]
                for _ in range(40)]
        for key in keys:
            node = root_node
            for token in key:
                node = node.children.setdefault(token, Node())
        queries = [rng.choice(keys)[:rng.randrange(10)] for _ in range(80)]
        nodes = []
        for key in queries:
            node = root_node
            for token in key:
                node = node.children[token]
            nodes.append(node)
        order = ns["_dfs_weight_order"](root_node, nodes, lambda n: n)
        inputs.append(f"dfs-tree 0 0 0 0 {len(keys)} {len(queries)}\n" +
                      "".join(str(len(k)) + " " + " ".join(map(str, k)) + "\n"
                              for k in keys + queries))
        expected.append(" ".join(map(str, order)))
        labels.append(("dfs-tree", trial))
    output = subprocess.check_output([sys.argv[1]], input="".join(inputs), text=True)
    actual = [s.strip() for s in output.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    for label, a, e in zip(labels, actual, expected):
        assert a == e, (label, a, e)
    print(f"{len(expected)}/{len(expected)} policy cases match upstream {PIN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
