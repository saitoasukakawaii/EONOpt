"""Native training-objective adapter for existing receipt-backed sensitivity campaigns."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    def unique(pairs):
        value=dict(pairs);require(len(value)==len(pairs),'duplicate JSON key');return value
    def invalid(value):
        raise ValueError('invalid JSON constant '+value)
    with Path(path).open('rb') as stream:
        raw=stream.read(4*1024*1024+1)
    require(len(raw)<=4*1024*1024,'sampling byte limit')
    return json.loads(raw,object_pairs_hook=unique,parse_constant=invalid)


def finite(x):
    require(type(x) in (float,int) and math.isfinite(x),'invalid numeric sample')
    return float(x)


def outputs(request):
    train=[e for e in request['experiments'] if e['role']=='train']
    require(bool(train),'missing training experiments')
    return ['training_objective']+['training_cost_'+str(i+1) for i in range(len(train))]


def spec(request,runner,timeout):
    # This trusted caller preflights the same bytes that will be staged;
    # the execution runner rechecks the input and executable identities.
    import native_periodic_task as task
    request=Path(request).resolve(strict=True);runner=Path(runner).resolve(strict=True)
    plan=task.preview(request,runner,timeout)
    require(digest(request)==plan['request_sha256'],'sample request changed')
    config=read(request)
    names=[p['name'] for p in config['parameters']]
    return {'parameters':names,'responses':outputs(config),'deterministic':True,
            'command':[sys.executable,'-E','-s','native_periodic_sample.py','worker',
                       '--runner',str(runner),'--request-sha256',plan['request_sha256'],
                       '--runner-sha256',plan['runner_sha256'],'--timeout',str(timeout)],
            'inputs':{'native_periodic_sample.py':str(Path(__file__).resolve()),
                      'native-request.json':str(request)},
            'identity_files':[str(runner)],'timeout_seconds':timeout+10,
            'identity':{'solver_revision':plan['runner_sha256'],'configuration_id':plan['task_sha256'],
                        'data_id':plan['request_sha256'],'environment_id':'native-periodic-sensitivity-v1','seed':0}}


def space_text(request):
    import gui_parameters as gp
    lines=[]
    for p in request['parameters']:
        name=gp.name(p['name'])
        lo,hi,x=(finite(p[k]) for k in ('lower','upper','initial'))
        gp.bounds(lo,hi,x,p['scale'])
        lines.append('{} {:.17g} {:.17g} {}\n'.format(name,lo,hi,p['scale']))
    require(len(lines)>0,'empty parameter space')
    return ''.join(lines)


def worker(runner,request_sha,runner_sha,timeout):
    require(type(timeout) is int and 1<=timeout<=3600,'invalid sampling timeout')
    runner=Path(runner).resolve(strict=True)
    require(digest(runner)==runner_sha and digest('native-request.json')==request_sha,'staged native identity mismatch')
    config=read('native-request.json');values=read('parameters.json')
    require(isinstance(values,dict) and set(values)=={p['name'] for p in config['parameters']},
            'sample parameter layout')
    for p in config['parameters']:
        x=finite(values[p['name']])
        require(p['lower']<=x<=p['upper'],'sample outside bounds')
        p['initial']=x
    with Path('sample-request.json').open('x',encoding='ascii') as stream:
        json.dump(config,stream,allow_nan=False,sort_keys=True,separators=(',',':'))
    with Path('sample-report.json').open('xb') as raw:
        subprocess.run([str(runner),'sample-training',str(Path('sample-request.json').resolve())],
                       stdout=raw,check=True,timeout=timeout)
    require(digest(runner)==runner_sha and digest('native-request.json')==request_sha,'native sampling identity drift')
    result=read('sample-report.json')
    train=[e for e in config['experiments'] if e['role']=='train']
    require(result['schema']=='eonopt.native-periodic-result.v1' and result['status']=='sampled_training' and
            result['training_model_callbacks']==len(train)<=config['training_budget'] and
            result['holdout_model_callbacks']==0,'native sampling callback contract')
    require(len(result['training_costs'])==len(train),'native sampling cost count')
    costs=[]
    for e,c in zip(train,result['training_costs']):
        require(c['name']==e['name'] and c['rows']==len(e['observations']),'native sample cost order')
        costs.append(finite(c['objective']))
    total=finite(result['training_objective'])
    require(all(c>=0 for c in costs) and math.isclose(total,math.fsum(costs),rel_tol=2e-10,abs_tol=1e-12),
            'native sample objective mismatch')
    with Path('responses.json').open('x',encoding='ascii') as stream:
        json.dump({'responses':[total,*costs]},stream,allow_nan=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('spec')
    s.add_argument('--request',type=Path,required=True);s.add_argument('--runner',type=Path,required=True)
    s.add_argument('--timeout',type=int,default=300)
    s.add_argument('--output',type=Path,required=True)
    s=sub.add_parser('space');s.add_argument('--request',type=Path,required=True)
    s=sub.add_parser('worker')
    s.add_argument('--runner',type=Path,required=True);s.add_argument('--request-sha256',required=True)
    s.add_argument('--runner-sha256',required=True);s.add_argument('--timeout',type=int,required=True)
    a=p.parse_args()
    try:
        if a.command=='spec':
            import gui_parameters as gp
            require(a.output.resolve() not in {a.request.resolve(),a.runner.resolve()},'sample output alias')
            gp.publish(a.output,spec(a.request,a.runner,a.timeout))
        elif a.command=='space':
            sys.stdout.write(space_text(read(a.request)))
        else:
            worker(a.runner,a.request_sha256,a.runner_sha256,a.timeout)
    except Exception as exc:
        p.exit(1,f'error: {exc}\n')


if __name__=='__main__':
    main()
