"""Compare captured production GPU merge boundaries, without recomputation."""
import json
import os
from pathlib import Path
import sys


def main():
    native = os.environ.get("QVAC_GRID_MM_BOUNDARY_NATIVE")
    upstream = os.environ.get("QVAC_GRID_MM_BOUNDARY_UPSTREAM")
    model = os.environ.get("QVAC_GRID_TEST_QWEN3_5_MODEL")
    if not all((native, upstream, model)):
        print("QVAC_GRID_TEST_SKIPPED: actual native/upstream GPU boundary captures required")
        return
    import numpy as np
    config = json.loads((Path(model) / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]

    def frames(root, mixed_only=False):
        result = []
        for path in Path(root).glob("rank0-*.json"):
            meta = json.loads(path.read_text())
            if mixed_only and len(meta.get("slots", [])) < 2:
                continue
            prefix = str(path.with_suffix(""))
            ids = np.fromfile(prefix + "-ids.bin", dtype=np.int64)
            embeds = np.fromfile(prefix + "-embeds.bin", dtype=np.uint16)
            assert ids.size == meta["tokens"]
            assert embeds.size == meta["tokens"] * meta["hidden"]
            result.append((np.clip(ids, 0, vocab - 1), embeds.reshape(meta["tokens"], meta["hidden"])))
        return result

    left, right = frames(native, mixed_only=True), frames(upstream)
    if not left or not right:
        print("QVAC_GRID_TEST_SKIPPED: target GPU boundary capture missing")
        return
    checks = []
    for ids, embeds in left:
        # Upstream merges after padding the prefill graph bucket. Native merges
        # the real rows before graph preparation; compare those same real rows.
        matches = [value[:len(ids)] for tokens, value in right
                   if len(tokens) >= len(ids) and np.array_equal(ids, tokens[:len(ids)])]
        assert matches, "upstream capture has different input token IDs"
        counts = [np.count_nonzero(embeds != value, axis=1) for value in matches]
        best = min(counts, key=lambda value: int(value.sum()))
        checks.append(dict(exact=not bool(best.sum()), elements=int(embeds.size),
                           differing_elements=int(best.sum()),
                           differing_rows=np.flatnonzero(best).tolist()))
    report = dict(passed=all(row["exact"] for row in checks), checks=checks,
                  reference="actual pinned upstream GPU merge; no CPU processor/encoder oracle")
    (Path(native).parent / "boundary-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    assert report["passed"], report


if __name__ == "__main__":
    main()
