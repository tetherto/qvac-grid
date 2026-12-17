"""Fail closed when provenance or observed configuration is incomplete."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def autotune_evidence(entry):
    if not isinstance(entry,dict):raise ValueError('missing autotune validation record')
    path=Path(entry['path'])
    if sha256(path)!=entry['sha256']:raise ValueError('autotune validation record changed')
    record=json.loads(path.read_text())
    if record.get('status')!='pass' or not record.get('complete_candidate_set'):
        raise ValueError('autotuning or its complete candidate set is unvalidated')
    if not record.get('raw_files'):raise ValueError('missing autotune raw evidence')
    for source in record['raw_files']:
        if sha256(source['path'])!=source['sha256']:raise ValueError('autotune raw evidence changed')
    return dict(path=str(path),sha256=entry['sha256'],status='pass')


def matched_settings(observed,expected,production_defaults=False):
    if not observed:raise ValueError('missing observed runtime settings')
    errors=[]
    if not production_defaults:
        for key,value in expected.items():
            if key not in observed:errors.append('unobserved setting: '+key)
            elif observed[key]!=value:errors.append(f'resolved setting {key}: {observed[key]!r} != {value!r}')
    return errors


def completed_forwards(trace,ranks,output_tokens):
    ids={rid for event in trace['events'] for rid in
         (event['payload']['rid'] if isinstance(event['payload']['rid'],list) else [event['payload']['rid']])}
    if not ranks:return False
    for rows in ranks:
        counts={rid:0 for rid in ids}
        for row in rows:
            if row['mode']=='decode':
                for rid in row.get('request_ids') or []:
                    if rid in counts:counts[rid]+=1
        # Every emitted decode token needs a forward. Production overlap may
        # already have launched another forward when the last token completes;
        # retain that work in the traces and throughput denominator as well.
        if any(count<output_tokens-1 for count in counts.values()):return False
    return True


def validate_warmup(response,size,output_tokens):
    rows=response if isinstance(response,list) else [response]
    if len(rows)!=size:raise ValueError('warmup response count differs')
    for row in rows:
        ids=row.get('output_ids') or [x[1] for x in row.get('meta_info',{}).get('output_token_logprobs',[])]
        if len(ids)!=output_tokens:raise ValueError('warmup output token count differs')
