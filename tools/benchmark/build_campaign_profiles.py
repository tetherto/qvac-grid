#!/usr/bin/env python3
"""Build fixed-shape campaign and ordinary correctness-server launch profiles.

No host, checkpoint, device count, image or install path is implicit. The
result is input to qualification_campaign.initialize and remains unqualified
until its complete immutable evidence ledger passes.
"""
import argparse
import json
from pathlib import Path


def build(config):
    spec=config['host']
    source=spec['source'];build=spec['build'];model=spec['checkpoint']
    python=spec['controller_python']
    tools=source+'/tools/benchmark'
    profiles={};executors={}
    for engine in ('pinned-matched','native','latest-matched','pinned-default','latest-default'):
        native=engine=='native';family=engine.split('-')[0]
        env=spec['environments'][family]
        variables=dict(env['variables'])
        if native:
            variables.setdefault('QVAC_GRID_TRITON_COMPILE_SCRIPT',
                                 spec.get('native_compile_script',source+'/tools/aot/triton_compile_sidecar.py'))
        def docker(kind):
            command=['docker','run','-d','--name','{'+('fixed_name' if kind=='fixed' else 'server_name')+'}',
                     '--network','host','--shm-size',spec['shm_size'],'--gpus',spec['docker_gpus']]
            for mount in spec['mounts']:command+=['--mount',mount]
            for key,value in variables.items():command+=['-e',key+'='+value]
            if not native and kind=='fixed':
                command+=['-e','QVAC_GRID_UPSTREAM_TRACE_DIR={run}/fixed-observer']
            return command+[env['image']]
        profile=dict(url=spec['url'])
        cache_variables = (('QVAC_GRID_TRITON_COMPILE_CACHE_DIR',) if native else
            ('TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'FLASHINFER_WORKSPACE_BASE', 'SGLANG_CACHE_DIR',
             'XDG_CACHE_HOME', 'TMPDIR'))
        profile['compile_caches'] = {key: variables[key] for key in cache_variables if key in variables}
        if native:
            profile['fixed_launch']=docker('fixed')+[build+'/qvac_grid_fixed_shape_native',model,
                spec['native_package']+'/manifest.json','{jobs}','{tp}','{run}/fixed']
            profile['server_launch']=docker('http')+[build+'/qvac_grid_server','--model',model,
                '--artifacts',spec['native_artifacts'],'--tp-size','{tp}',*spec['matched_native_args'],
                '--host',spec['bind_host'],'--port',str(spec['port'])]
        else:
            args=spec['default_upstream_args'] if engine.endswith('-default') else spec['matched_upstream_args']
            profile['fixed_launch']=docker('fixed')+['python',tools+'/fixed_shape_upstream.py',
                '--fixed-shape-job','{jobs}','--model-path',model,'--tp-size','{tp}',*args]
            profile['server_launch']=docker('http')+['python','-m','sglang.launch_server',
                '--model-path',model,'--tp-size','{tp}',*args,'--host',spec['bind_host'],'--port',str(spec['port'])]
        profiles[engine]=profile
        base=[python,tools+'/campaign_engine.py']
        common=['--root','{root}','--round','{round}','--tp','{tp}','--engine','{engine}']
        executors[engine]=dict(supported_suites=['fixed'],start=base+['start']+common,stop=base+['stop']+common,
            cell=[python,tools+'/campaign_cell.py','--root','{root}','--job','{job}','--output','{output}'])
    config['engine_profiles']=profiles
    config['executor']=dict(engines=executors,prepare=spec['prepare'],restore=spec['restore'],
        startup_timeout_seconds=spec['startup_timeout_seconds'],cell_timeout_seconds=spec['cell_timeout_seconds'])
    return config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('specification',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();config=build(json.loads(a.specification.read_text()))
    with a.output.open('x') as f:json.dump(config,f,indent=2)
if __name__=='__main__':main()
