"""Bound each cell's trace reads without discarding the complete server log."""
import json
from pathlib import Path


def complete_offset(path):
    path=Path(path)
    with path.open('rb') as f:
        f.seek(0,2);end=f.tell();stop=end
        while stop:
            start=max(0,stop-65536);f.seek(start);block=f.read(stop-start)
            newline=block.rfind(b'\n')
            if newline>=0:return start+newline+1
            stop=start
    return 0


def read_window(path,start):
    end=complete_offset(path)
    if end<start:raise ValueError('forward trace was truncated')
    with Path(path).open('rb') as f:f.seek(start);data=f.read(end-start)
    return [json.loads(line) for line in data.splitlines()],data,end
