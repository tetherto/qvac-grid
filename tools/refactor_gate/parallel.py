#!/usr/bin/env python3
"""Dispatch independently claimed model/TP jobs to installed host gates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import time


def validate(rows, hosts):
    used = {}
    names = set()
    for row in rows:
        name = row['model'] + '-tp' + str(row['tp'])
        if name in names: raise ValueError('duplicate model/TP placement: '+name)
        names.add(name)
        host = hosts[row['host']].get('host')
        if not isinstance(host, str) or not host.strip():
            raise ValueError('configure an SSH host for '+row['host']+' in --hosts')
        gpus = set(row['gpus'])
        if len(gpus) != len(row['gpus']) or len(gpus) != row['tp']:
            raise ValueError('placement needs exactly TP distinct GPUs')
        cores = set()
        for part in row['cpus'].split(','):
            ends = list(map(int, part.split('-')))
            cores.update(range(ends[0], ends[-1]+1))
        previous = used.setdefault(host, (set(), set(), set()))
        ports = {row['port'], row['port']+1}
        if gpus & previous[0] or cores & previous[1] or ports & previous[2]:
            raise ValueError('overlapping GPUs, CPU cores or ports on '+host)
        previous[0].update(gpus); previous[1].update(cores); previous[2].update(ports)
    if not rows: raise ValueError('empty placement matrix')


def ssh(host, command):
    return subprocess.check_output(['ssh',host,command], text=True).strip()


def run(row, hosts, args):
    host = hosts[row['host']]['host']
    name = row['model']+'-tp'+str(row['tp'])
    # Resolve HOME remotely, without relying on shell expansion inside quoted argv.
    home = ssh(host, 'printf %s "$HOME"')
    root = home+'/gate'
    out = root+'/results/'+args.out.name+'/'+name
    argv = [root+'/refactor_gate.sh','--repo',root+'/repo', '--base',args.base,
            '--candidate',args.candidate,'--models',row['model'],'--tp',str(row['tp']),
            '--gpus',','.join(map(str,row['gpus'])),'--host-profile',row['host'],
            '--cpus',row['cpus'],'--port',str(row['port']),'--windows',str(getattr(args,'windows',2)),'--out',out]
    if args.kernel_trace: argv.append('--kernel-trace')
    if getattr(args,'quick',False): argv.append('--quick')
    # Each detached shell writes exit status even when the gate fails before gate.json.
    script = shlex.join(argv)+'; result=$?; printf "%s" "$result" > '+shlex.quote(out+'.exit')
    ssh(host, 'mkdir -p '+shlex.quote(str(Path(out).parent)))
    ssh(host, 'test ! -e '+shlex.quote(out)+' && test ! -e '+shlex.quote(out+'.exit')+' && mkdir '+shlex.quote(out+'.job'))
    pid = ssh(host, 'setsid nohup bash -c '+shlex.quote(script)+' > '+shlex.quote(out+'.log')+' 2>&1 < /dev/null & echo $!')
    ssh(host, 'printf %s '+shlex.quote(pid)+' > '+shlex.quote(out+'.job/pid'))
    while True:
        status = ssh(host, 'if test -f '+shlex.quote(out+'.exit')+'; then cat '+shlex.quote(out+'.exit')+'; elif ! kill -0 '+str(int(pid))+' 2>/dev/null; then echo lost; fi')
        if status: break
        time.sleep(30)
    raw = ssh(host, 'cat '+shlex.quote(out+'/gate.json')+' 2>/dev/null || true')
    report = json.loads(raw) if raw else {'status':'FAIL','error':'missing gate.json'}
    (args.out/(name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    return name, dict(status='PASS' if status=='0' and report.get('complete') and report['status']=='PASS' else 'FAIL',
                      host=host, raw_root=out, exit_status=status,
                      revisions={side: tree['revision'] for side,tree in report.get('trees',{}).items()})


def revision_consistency(checks):
    revisions = {side: {c.get('revisions',{}).get(side) for c in checks.values()} for side in ('base','candidate')}
    return dict(status='PASS' if checks and all(len(values)==1 and None not in values for values in revisions.values()) else 'FAIL',
                revisions={side:sorted(str(v) for v in values) for side,values in revisions.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base','candidate','placements','out'): p.add_argument('--'+key, required=True)
    p.add_argument('--kernel-trace',action='store_true')
    p.add_argument('--quick',action='store_true')
    p.add_argument('--windows',type=int,default=2)
    p.add_argument('--hosts',type=Path,default=Path(__file__).with_name('hosts.json'),
                   help='Deployment file with explicit SSH destinations; shipped profiles have none')
    args = p.parse_args()
    if args.quick and args.kernel_trace: p.error('--quick cannot include --kernel-trace')
    hosts = json.loads(args.hosts.read_text())
    rows = json.loads(Path(args.placements).read_text())
    validate(rows, hosts)
    args.out = Path(args.out).expanduser().resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    def job(row):
        try: return run(row,hosts,args)
        except Exception as error:
            return row['model']+'-tp'+str(row['tp']), dict(status='FAIL',error=str(error))
    with ThreadPoolExecutor(max_workers=len(rows)) as pool:
        checks = dict(pool.map(job,rows))
    checks['revision-consistency'] = revision_consistency(checks)
    report = dict(status='PASS' if all(c['status']=='PASS' for c in checks.values()) else 'FAIL', checks=checks)
    (args.out/'gate.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.out/'gate.md').write_text('# Refactor gate: '+report['status']+'\n\n'+'\n'.join('- '+k+': '+v['status'] for k,v in checks.items())+'\n')
    return int(report['status']!='PASS')

if __name__=='__main__': raise SystemExit(main())
