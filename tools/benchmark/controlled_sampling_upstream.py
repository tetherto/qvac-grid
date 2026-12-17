"""Observe the production sampler on frozen logits at a controlled batch shape.

Called after fixed-shape execution, outside all measured forward intervals.
The common logits and explicit penalty history isolate the sampler from HTTP
scheduling, cache reuse and batch-dependent model arithmetic.
"""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path


def sampling_inputs(fixture, output):
    """Select pinned logits for every controlled sampler comparison."""
    reference = fixture['job'].get('reference_fixture')
    directory = Path(output)
    if reference:
        reference = Path(reference)
        fixture = json.loads(reference.read_text())
        directory = reference.parent
    source = next(s for s in reversed(fixture['steps'])
                  if s.get('logits_file') and not s['decode'])
    path = directory / source['logits_file']
    return fixture, source, path.read_bytes(), path


def validate(runner, batch, fixture, output, draws=2048, seed=1234, rank=0):
    import torch
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_params import SamplingParams

    if draws <= 0: raise ValueError('sampling draws must be positive')
    fixture,source,raw,source_path=sampling_inputs(fixture,output)
    logits_file=source['logits_file']
    if source_path.parent != output:
        logits_file='sampling-reference-logits.f32'
        if rank==0:
            with (output/logits_file).open('xb') as f:f.write(raw)
    size=source['real_batch']
    logits=torch.frombuffer(bytearray(raw),dtype=torch.float32).reshape(size,-1).to(runner.device)
    configurations={
        'temperature':dict(temperature=1.0),
        'top_k_top_p':dict(temperature=1.0,top_k=20,top_p=.95),
        'top_p_min_p':dict(temperature=.7,top_p=.8,min_p=.05),
        'penalties':dict(temperature=.6,repetition_penalty=1.1,frequency_penalty=.3,presence_penalty=.2),
    }
    common=dict(schema=2,batch=size,vocab=logits.shape[1],draws=draws,seed=seed,
                logits_file=logits_file,logits_sha256=hashlib.sha256(raw).hexdigest(),cases=[])
    result=dict(cases=[])
    # Keep ordinary ScheduleBatch/Req objects and production SamplingBatchInfo.
    sampling_batch=copy.copy(batch)
    sampling_batch.reqs=[copy.copy(req) for req in batch.reqs]
    for name,parameters in configurations.items():
        params=dict(temperature=1.,top_k=-1,top_p=1.,min_p=0.,repetition_penalty=1.,
                    frequency_penalty=0.,presence_penalty=0.,**{})
        params.update(parameters)
        for req in sampling_batch.reqs:req.sampling_params=SamplingParams(**params)
        info=SamplingBatchInfo.from_schedule_batch(sampling_batch,logits.shape[1])
        history=[[ids[-1],source['output_ids'][i]] if name=='penalties' else []
                 for i,ids in enumerate(fixture['job']['input_ids'])]
        for column in range(len(history[0])):
            info.penalizer_orchestrator.cumulate_output_tokens(torch.tensor(
                [row[column] for row in history],device=logits.device,dtype=torch.int64))
        positions=torch.tensor(source['sequence_lengths'],device=logits.device)
        torch.cuda.manual_seed(seed)
        histogram=Counter();per_row=[Counter() for _ in range(size)];all_finite=True
        for _ in range(draws):
            values=LogitsProcessorOutput(next_token_logits=logits.clone())
            runner._preprocess_logits(values,info)
            tokens=runner.sampler(values,info,True,[0]*size,[None]*size,positions)
            ids=tokens.cpu().tolist();histogram.update(ids)
            for row,token in zip(per_row,ids):row[token]+=1
            lp=values.next_token_logprobs
            all_finite &= bool(torch.isfinite(lp).all().item())
        common['cases'].append(dict(name=name,parameters=params,penalty_history=history))
        result['cases'].append(dict(name=name,histogram=dict(histogram),histograms_per_row=[dict(row) for row in per_row],draws_per_row=draws,
                                   sampled_logprobs_finite=all_finite))
    files=[(f'sampling-upstream-rank-{rank}.json',result)]
    if rank==0:files.extend([('sampling-fixture.json',common),('sampling-upstream.json',result)])
    for name,value in files:
        with (output/name).open('x') as f:json.dump(value,f,indent=2)
