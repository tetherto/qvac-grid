"""Audit SGLang autotune warnings before accepting an optimized baseline.

A graph can permanently capture FlashInfer's untuned default tactic without
profiling during measured replay. Candidate-probe success and zero measured
profiling calls therefore do not by themselves prove model-shape coverage.
"""
import hashlib
from pathlib import Path
import re


def audit(path):
    path=Path(path)
    raw=path.read_bytes()
    text=raw.decode('utf-8',errors='replace')
    misses=sorted(set(re.findall(
        r'No tuned config covers [^\r\n]*?falling back to runner=[^\s]+ tactic=[^\s.]+',text)))
    return dict(status='fail' if misses else 'pass',uncovered_configurations=misses,
                log=str(path),sha256=hashlib.sha256(raw).hexdigest(),
                scope='upstream log through cell completion, including startup graph capture')
