#!/usr/bin/env python3
"""Execute a frozen fixed-shape cell and append raw evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import campaign_engine as engines
from compare_controlled_sampling import compare as compare_sampling
from fixed_evidence import summarize as summarize_fixed,correctness,read_rows
from memory_evidence import summarize as summarize_memory
from compilation_evidence import audit as audit_compilation
from evidence_contract import autotune_evidence,matched_settings
from autotune_coverage import audit as audit_autotune_coverage


def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2)


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def observe_autotune_coverage(result,root,cell,output):
    if cell['engine']=='native':return
    values=engines.settings(root,cell)[3]
    name=values['fixed_name']
    path=output.parent/'autotune-coverage.log'
    with path.open('xb') as log:
        subprocess.run(['docker','logs',name],stdout=log,stderr=subprocess.STDOUT,check=True)
    coverage=audit_autotune_coverage(path)
    save(output.parent/'autotune-coverage.json',coverage)
    result['autotune_coverage']=coverage
    result['raw_files'] += [str(path),str(output.parent/'autotune-coverage.json')]
    if coverage['status']!='pass':
        result.setdefault('errors',[]).append('FlashInfer model shapes used untuned default tactics')


def fixed(root,cell,job,output):
    directory=engines.wait_fixed(root,cell,job['configuration']['executor']['cell_timeout_seconds'])
    reference=engines.reference_directory(root,cell)
    native=cell['engine']=='native'
    fixture_path=(reference if native else directory)/'fixture-rank-0.json'
    fixture=json.loads(fixture_path.read_text())
    paths=[directory/'native.jsonl'] if native else [directory/f'rank-{i}.jsonl' for i in range(cell['tp'])]
    ranks=[read_rows(path) for path in paths]
    result=summarize_fixed(fixture,ranks,native)
    verdict=correctness(reference/'fixture-rank-0.json',fixture_path,ranks[0],native)
    sf=json.loads((reference/'sampling-fixture.json').read_text())
    if file_sha(reference/sf['logits_file'])!=sf['logits_sha256']:raise ValueError('reference logits changed')
    if not native:
        candidate_sf=json.loads((directory/'sampling-fixture.json').read_text())
        for field in ('logits_sha256','batch','vocab','cases'):
            if candidate_sf[field]!=sf[field]:raise ValueError('controlled sampling input differs: '+field)
    sample=directory/('native-sampling.json' if native else 'sampling-upstream.json')
    sampling=compare_sampling(sf,json.loads((reference/'sampling-upstream.json').read_text()),json.loads(sample.read_text()))
    save(output.parent/'sampling-comparison.json',sampling)
    verdict['sampling_distribution']=sampling['status']
    result.update(correctness=verdict,status='completed',
        raw_files=[str(path) for path in paths]+[str(fixture_path),str(sample),str(reference/'sampling-fixture.json')],
        reference_fixture_sha256=file_sha(reference/'fixture-rank-0.json'))
    first=next(r for r in ranks[0] if r.get('kind') in ('startup','iteration'))
    result['cold_start']=dict(seconds=first.get('cold_start_seconds',first.get('seconds',0)),
                              model_reused=first.get('model_reused',False),raw=str(paths[0]))
    # The native package ships autotune choices validated on SGLang; baseline
    # startup logs and a passed operation-level test are required in plan
    # provenance.
    result['autotune_validation']=autotune_evidence(job['configuration'].get('autotune_validation',{}).get(cell['engine']))
    result['optimization_evidence']['autotune_valid']=True
    result['resolved_settings']=fixture.get('resolved_settings',{}) if not native else first.get('resolved_settings',{})
    measured=[row for rank in ranks for row in rank if row.get('kind')=='iteration' and row['iteration']>=fixture['job']['warmups']]
    observe_memory(result,engines.run_directory(root,cell),min(row['started_unix'] for row in measured),max(row['finished_unix'] for row in measured),cell,job['configuration'],output)
    return result


def observe_memory(result,run,start,end,cell,config,output):
    memory=summarize_memory(run/'memory.jsonl',start,end,cell['tp'],config['memory_sample_interval_ms'])
    save(output.parent/'memory-summary.json',memory)
    result['allocator_peak_bytes_per_rank']=result['metrics'].get('peak_gpu_bytes_per_rank', [])
    result['metrics']['peak_gpu_bytes_per_rank']=memory['peak_bytes_per_rank']
    result['memory_observation']=memory
    result['raw_files'].append(str(run/'memory.jsonl'))
    roots = config['engine_profiles'][cell['engine']]['compile_caches']
    roots = {name: path.format(tp=cell['tp']) for name, path in roots.items()}
    compilation = audit_compilation(roots, [[start, end]])
    save(output.parent/'compilation-summary.json', compilation)
    result['compilation_observation'] = compilation
    result['raw_files'].append(str(output.parent/'compilation-summary.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--job',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();job=json.loads(a.job.read_text());cell=job['cell'];config=job['configuration']
    if cell['suite'] != 'fixed':
        p.error('built-in campaign adapter supports fixed cells only; native HTTP trace was retired')
    result=fixed(a.root,cell,job,a.output)
    observe_autotune_coverage(result,a.root,cell,a.output)
    result.update(revisions={key:config[key] for key in ('native_revision','pinned_revision','latest_revision','checkpoint_revision')},
                  )
    expected=dict(config['resolved_settings'],tp_size=cell['tp'])
    keys=('tp_size','max_total_tokens','max_mamba_cache_size','page_size','mamba_ssm_dtype','attention_backend','kv_cache_dtype','disable_custom_all_reduce','decode_graph_buckets','prefill_graph_buckets')
    expected={k:v for k,v in expected.items() if k in keys}
    result['observed_runtime_settings']=result.get('resolved_settings',{})
    result['resolved_settings']={k:v for k,v in result['observed_runtime_settings'].items() if k in keys}
    result.setdefault('errors',[]).extend(matched_settings(result.get('resolved_settings'),expected,cell['engine'].endswith('-default')))
    save(a.output,result)
if __name__=='__main__':main()
