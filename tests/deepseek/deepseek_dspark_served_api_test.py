#!/usr/bin/env python3
"""Scoped DSpark API/lifecycle gate consuming the saved pinned request corpus."""
import json
import os
from pathlib import Path
import re
import sys
import urllib.request


def main():
    url=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL')
    reference=os.environ.get('QVAC_GRID_TEST_DSPARK_REFERENCE')
    output=os.environ.get('QVAC_GRID_TEST_DSPARK_RESULT')
    if not url or not reference or not Path(reference).is_file() or not output:return 77
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    def save(name,value):(out/name).write_text(json.dumps(value,indent=2))
    def api(path,data=None):
        req=urllib.request.Request(url+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=600) as f:
            raw=f.read()
            if not raw:return None
            try:return json.loads(raw)
            except (ValueError,UnicodeError):return dict(raw_response=raw.decode(errors='replace'))
    cases=json.loads(Path(reference).read_text());records=[]
    if '--post-flush-only' in sys.argv:
        save('flush.json',api('/flush_cache',{}));reply=api('/generate',cases[-1]['request'])
        assert reply.get('output_ids');save('post-flush.json',reply)
        save('result.json',dict(completed=True,post_flush=True,previous_api_cases_preserved=True,tokens_informational=True));print('PASS served API post-flush',flush=True);return 0
    for case in cases:
        request=case['request'];reply=api('/generate',request)
        assert reply.get('output_ids') and not reply.get('error'),reply
        if case['label']=='regex-grammar':assert re.fullmatch('[0-9]{1,8}',reply['text']),reply
        records.append(dict(label=case['label'],request=request,response=reply));save('requests.json',records)
        print('PASS served API',case['label'],flush=True)
    request=dict(cases[0]['request']);request['stream']=True
    def stream(payload):
        req=urllib.request.Request(url+'/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        return urllib.request.urlopen(req,timeout=600)
    frames=[]
    with stream(request) as f:
        for raw in f:
            if not raw.startswith(b'data:'):continue
            data=raw[5:].strip()
            if data==b'[DONE]':break
            frames.append(json.loads(data))
    assert frames and any(x.get('output_ids') or x.get('text') for x in frames)
    save('stream.json',dict(request=request,frames=frames));print('PASS served API SSE',flush=True)
    rid='native-dspark-owned-cancel-'+str(os.getpid());request=dict(input_ids=cases[0]['request']['input_ids'],sampling_params=dict(temperature=.7,max_new_tokens=1024,ignore_eos=True),rid=rid,stream=True)
    frames=[];aborted=False
    with stream(request) as f:
        for raw in f:
            if not raw.startswith(b'data:'):continue
            data=raw[5:].strip()
            if data==b'[DONE]':break
            frame=json.loads(data);frames.append(frame)
            if not aborted and (frame.get('output_ids') or frame.get('text')):abort=api('/abort_request',dict(rid=rid));aborted=True
    assert aborted;save('cancel.json',dict(request=request,frames=frames,abort_response=abort));print('PASS served API owned cancel',flush=True)
    continuation=api('/generate',cases[-1]['request']);assert continuation.get('output_ids');save('post-cancel.json',continuation)
    save('flush.json',api('/flush_cache',{}));reply=api('/generate',cases[-1]['request']);assert reply.get('output_ids');save('post-flush.json',reply)
    save('result.json',dict(completed=True,corpus_cases=len(cases),stream=True,owned_cancel=True,post_cancel=True,post_flush=True,tokens_informational=True))
    return 0

if __name__=='__main__':sys.exit(main())
