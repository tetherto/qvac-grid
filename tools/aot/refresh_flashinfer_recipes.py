#!/usr/bin/env python3
"""Refresh the FlashInfer recipes that package templates record.

A FlashInfer recipe's identity (recipe_sha256) digests its whole spec entry,
including its "packages" list, so adding a package to a recipe in
kernels/specs/flashinfer_jit_modules.json changes the recorded identity in
every template that lists that recipe. Run this after such an edit (or after
merging branches that made one); tests/runtime/flashinfer_runtime_test.py
checks the result. The recipes a template lists stay the same: only their
records are rewritten, in the template's own formatting.

  tools/aot/refresh_flashinfer_recipes.py [--check]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import flashinfer_runtime  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="report stale templates; write nothing")
    args = parser.parse_args()
    stale = 0
    for path in sorted((ROOT / "kernels/packages").glob("*/*/manifest.json")):
        text = path.read_text()
        manifest = json.loads(text)
        records = {record["operation"]: record for record in
                   flashinfer_runtime.runtime_records(path.parent.name, manifest["target"])}
        current = manifest.get("flashinfer_modules", [])
        unknown = [r["operation"] for r in current if r["operation"] not in records]
        if unknown:
            raise SystemExit(f"{path}: recipes missing from the spec: {', '.join(unknown)}")
        expected = [records[r["operation"]] for r in current]
        if current == expected:
            continue
        stale += 1
        print(f"{path.relative_to(ROOT)}: flashinfer_modules out of date")
        if args.check:
            continue
        manifest["flashinfer_modules"] = expected
        # The template's own indent: the width of its first nested line.
        second = text.split("\n", 2)[1]
        path.write_text(json.dumps(manifest, indent=len(second) - len(second.lstrip()),
                                   ensure_ascii=False) + "\n")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
