#!/usr/bin/env python3
"""Record SGLang's per-forward telemetry through its ordinary ZMQ publisher.

Use --enable-forward-pass-metrics and --forward-pass-metrics-ipc-name on the
server. The endpoint includes its DP-rank suffix. Counter gaps are retained;
a stream with gaps cannot establish complete batch-distribution evidence.
Run in the server's Python environment so decoding uses its schema.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import signal
import time


def split_message(frames):
    # The publisher sends (topic, big-endian sequence number, msgpack payload).
    if len(frames)!=3 or frames[0]!=b'' or len(frames[1])!=8:
        raise ValueError('invalid upstream forward-pass multipart message')
    return int.from_bytes(frames[1],'big'),frames[2]


def main():
    import zmq
    import msgspec
    from sglang.srt.observability.forward_pass_metrics import decode
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoint',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ready-file',type=Path,required=True)
    a=p.parse_args()
    stop=False
    def terminate(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,terminate)
    signal.signal(signal.SIGINT,terminate)
    ctx=zmq.Context()
    socket=ctx.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE,b'')
    socket.setsockopt(zmq.RCVHWM,100000)
    socket.connect(a.endpoint)
    previous=None
    try:
        with a.output.open('x') as out:
            # A ready file means a real heartbeat/message was received, not
            # merely that the asynchronous SUB connect was requested.
            while not stop:
                if not socket.poll(100):continue
                counter,raw=split_message(socket.recv_multipart())
                metrics=msgspec.to_builtins(decode(raw))
                if counter!=metrics['counter_id']:raise ValueError('frame and payload counters differ')
                gap=0 if previous is None else counter-previous-1
                out.write(json.dumps(dict(received_unix=time.time(),counter_gap=gap,
                    raw_sha256=hashlib.sha256(raw).hexdigest(),raw_msgpack_base64=base64.b64encode(raw).decode(),
                    metrics=metrics))+'\n');out.flush()
                if previous is None:
                    with a.ready_file.open('x') as f:
                        json.dump(dict(first_counter=counter,endpoint=a.endpoint),f)
                previous=counter
    finally:
        socket.close(linger=0);ctx.term()

if __name__=='__main__':main()
