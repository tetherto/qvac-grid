"""Globaltimer span observations; completion events carry no timing.

Each span reads two GPU timestamps, then copies them asynchronously into pinned
host memory. Serving never waits for this diagnostic copy. Both comparison
engines use this same timer even when confidential computing is off.
"""
class GpuTimer:
    def __init__(self,device):
        import torch
        from flashinfer.utils import get_globaltimer_kernel
        self.device=device
        self.record=get_globaltimer_kernel()
        if self.record is None:raise RuntimeError('upstream globaltimer unavailable; timing is unqualified')
        # Finish helper compilation and first launch before any observation.
        with torch.cuda.device(device):
            value=torch.empty(1,device='cuda',dtype=torch.int64)
            self.record(value);torch.cuda.current_stream().synchronize()
    def span(self):return GpuTimerSpan(self)

class GpuTimerSpan:
    def __init__(self,timer):
        import torch
        self.timer=timer
        self.stamps=torch.empty(2,device=timer.device,dtype=torch.int64)
        self.host=torch.empty(2,dtype=torch.int64,pin_memory=True)
        self.done=torch.cuda.Event(enable_timing=False)
    def begin(self):self.timer.record(self.stamps[:1])
    def end(self):
        import torch
        self.timer.record(self.stamps[1:])
        self.host.copy_(self.stamps,non_blocking=True)
        self.done.record(torch.cuda.current_stream(self.timer.device))
    def query(self):return self.done.query()
    def synchronize(self):self.done.synchronize()
    def milliseconds(self):
        if not self.done.query():raise RuntimeError('GPU timestamp copy incomplete')
        return (int(self.host[1])-int(self.host[0]))/1e6
