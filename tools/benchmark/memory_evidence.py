"""Aggregate sampled device memory only inside the observed measurement window."""
import json
from pathlib import Path


def summarize(path,start,end,ranks,interval_ms):
    if end<=start:raise ValueError('invalid memory observation window')
    peaks=[0]*ranks;identities=None;times=[]
    with Path(path).open() as f:
        for line in f:
            if not line.endswith('\n'):break
            row=json.loads(line);stamp=row['unix_seconds']
            if not start<=stamp<=end:continue
            devices=row['devices']
            if len(devices)!=ranks:raise ValueError('memory observer rank count differs')
            ids=[d['uuid'] for d in devices]
            if identities is None:identities=ids
            if ids!=identities:raise ValueError('memory observer devices changed')
            if any(d['used_bytes']<=0 or d['used_bytes']>d['total_bytes'] for d in devices):raise ValueError('invalid device memory observation')
            peaks=[max(x,d['used_bytes']) for x,d in zip(peaks,devices)];times.append(stamp)
    if not times:raise ValueError('missing device memory observations')
    gaps=[times[0]-start,end-times[-1],*[b-a for a,b in zip(times,times[1:])]]
    return dict(method='NVML device-global sampled maximum on exclusively owned GPUs',
        peak_bytes_per_rank=peaks,device_uuids=identities,samples=len(times),requested_interval_ms=interval_ms,
        maximum_observed_gap_seconds=max(gaps),window_unix=[start,end],raw_file=str(path))
