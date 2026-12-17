#!/usr/bin/env python3
"""Sample device-global NVML memory alongside exact allocator peak counters.

The campaign owns the selected devices exclusively. NVML includes driver,
collective and graph allocations outside Torch's allocator. Sampled maxima
are reported with their interval; they are not an exact allocation trace.
"""
import argparse
import ctypes
import ctypes.util
import json
from pathlib import Path
import signal
import time


class Memory(ctypes.Structure):
    _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--devices',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--interval-ms',type=float,required=True)
    a=p.parse_args()
    if a.interval_ms<=0:raise ValueError('positive sampling interval required')
    lib=ctypes.CDLL(ctypes.util.find_library('nvidia-ml') or 'libnvidia-ml.so.1')
    def check(result):
        if result:raise RuntimeError('NVML error '+str(result))
    check(lib.nvmlInit_v2())
    devices=[]
    for value in a.devices.split(','):
        handle=ctypes.c_void_p()
        if value.startswith('GPU-'):check(lib.nvmlDeviceGetHandleByUUID(value.encode(),ctypes.byref(handle)))
        else:check(lib.nvmlDeviceGetHandleByIndex_v2(int(value),ctypes.byref(handle)))
        uuid=ctypes.create_string_buffer(96);check(lib.nvmlDeviceGetUUID(handle,uuid,len(uuid)))
        devices.append((handle,uuid.value.decode()))
    stop=False
    def finish(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,finish);signal.signal(signal.SIGINT,finish)
    with a.output.open('x') as output:
        first=True
        while not stop:
            began=time.monotonic();values=[]
            for handle,uuid in devices:
                memory=Memory();check(lib.nvmlDeviceGetMemoryInfo(handle,ctypes.byref(memory)))
                values.append(dict(uuid=uuid,used_bytes=memory.used,total_bytes=memory.total))
            output.write(json.dumps(dict(unix_seconds=time.time(),devices=values))+'\n');output.flush()
            if first:
                with Path(str(a.output)+'.ready').open('x') as f:f.write('ready\n')
                first=False
            time.sleep(max(0,a.interval_ms/1000-(time.monotonic()-began)))
    check(lib.nvmlShutdown())
    with Path(str(a.output)+'.done').open('x') as f:f.write('completed\n')
if __name__=='__main__':main()
