"""Trusted local one-attempt native periodic task lifecycle and GUI evidence."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import gui_parameters as gp
import inverse_task as storage
import native_periodic_audit as auditor

SCHEMA='eonopt.native-periodic-task.v1'
VIEW='eonopt.native-periodic-view.v1'


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def bounded(path,limit):
    with Path(path).open('rb') as f:
        data=f.read(limit+1)
    require(len(data)<=limit,'native file byte limit')
    return data


def sha(data):
    return hashlib.sha256(data).hexdigest()


def preview_snapshot(request,runner,timeout):
    require(type(timeout) is int and 1<=timeout<=3600,'invalid native timeout')
    runner=Path(runner).resolve(strict=True)
    require(runner.is_file(),'native runner file required')
    raw=bounded(request,gp.MAX_BYTES)
    binary=storage.sha(runner)
    with tempfile.TemporaryDirectory(prefix='eonopt native preflight ') as tmp:
        staged=Path(tmp)/'request.json'
        staged.write_bytes(raw)
        config=gp.read(staged)
        proc=subprocess.run([str(runner),'validate',str(staged)],cwd=tmp,
                            check=True,capture_output=True,timeout=timeout)
        reply=Path(tmp)/'validated.json'
        require(len(proc.stdout)<=gp.MAX_BYTES,'native preflight byte limit')
        reply.write_bytes(proc.stdout)
        checked=gp.read(reply)
    require(storage.sha(runner)==binary,'native runner changed during preflight')
    require(checked['schema']=='eonopt.native-periodic-result.v1' and
            checked['status']=='validated_configuration' and checked['periodic_model_callbacks']==0,
            'native preflight failed')
    for k in ('training_budget','holdout_budget'):
        require(type(config[k]) is int and config[k]>0 and checked[k]==config[k],'native budget mismatch')
    runtime={name:storage.sha(Path(__file__).with_name(name)) for name in
             ('native_periodic_task.py','native_periodic_audit.py','inverse_task.py','gui_parameters.py')}
    body={'schema':SCHEMA,'request_sha256':sha(raw),'runner_path':str(runner),'runner_sha256':binary,
          'timeout_seconds':timeout,'preflight':checked,'runtime':runtime,
          'reserved_per_attempt':config['training_budget']+config['holdout_budget'],
          'scope':'one explicit fit attempt; declared full reservation, not independently instrumented launches'}
    return storage.seal(body,'task_sha256'),raw


def preview(request,runner,timeout=300):
    return preview_snapshot(request,runner,timeout)[0]


def phase(task,status,**extra):
    return storage.seal({'schema':'eonopt.native-periodic-state.v1','task_sha256':task['task_sha256'],
                         'status':status,'reserved_callbacks':0 if status=='prepared' else task['reserved_per_attempt'],
                         **extra},'state_sha256')


def prepare(request,runner,root,expected,timeout=300):
    task,raw=preview_snapshot(request,runner,timeout)
    require(expected==task['task_sha256'],'approved native task digest mismatch')
    root=Path(root).resolve();root.mkdir(exist_ok=False)
    (root/'request.json').write_bytes(raw)
    storage.write(root/'task.json',task)
    storage.write(root/'state.json',phase(task,'prepared'))
    return task


def load(root):
    task=storage.verify(storage.read(root/'task.json'),'task_sha256')
    state=storage.verify(storage.read(root/'state.json'),'state_sha256')
    require(task['schema']==SCHEMA and state['schema']=='eonopt.native-periodic-state.v1' and
            state['task_sha256']==task['task_sha256'] and
            state['status'] in ('prepared','running','failed','audit_failed','audited'),
            'invalid native task state')
    require(state['reserved_callbacks']==(0 if state['status']=='prepared' else task['reserved_per_attempt']),
            'native reservation mismatch')
    require(sha(bounded(root/'request.json',gp.MAX_BYTES))==task['request_sha256'],'native request changed')
    config=gp.read(root/'request.json')
    require(task['reserved_per_attempt']==config['training_budget']+config['holdout_budget'],
            'native reservation identity mismatch')
    return task,state,config


def check_runtime(task):
    require(storage.sha(task['runner_path'])==task['runner_sha256'],'native binary changed')
    for name,digest in task['runtime'].items():
        require(storage.sha(Path(__file__).with_name(name))==digest,'native controller changed')


def complete(root,task,config,result_sha):
    require(storage.sha(root/'result.json')==result_sha,'native result changed')
    result=storage.read(root/'result.json')
    checked=auditor.audit(config,result)
    require(storage.sha(root/'result.json')==result_sha and
            storage.sha(root/'request.json')==task['request_sha256'],'native evidence changed during audit')
    storage.write(root/'audit.json',checked)
    final=phase(task,'audited',result_sha256=result_sha,audit_sha256=storage.sha(root/'audit.json'))
    storage.write(root/'state.json',final)
    return final


def run(root):
    root=Path(root).resolve(strict=True)
    with storage.controller(root):
        task,state,config=load(root)
        if state['status']=='audited':
            return checked_evidence(root,task,state,config)[0]
        require(state['status']=='prepared','native task has consumed its single attempt; create a new approved task')
        check_runtime(task)
        storage.write(root/'state.json',phase(task,'running'))
        result_sha=None
        try:
            with (root/'result.json').open('xb') as out,(root/'stderr.log').open('xb') as err:
                subprocess.run([task['runner_path'],'fit',str(root/'request.json')],cwd=root,
                               stdout=out,stderr=err,check=True,timeout=task['timeout_seconds'])
            bounded(root/'result.json',storage.MAX_JSON)
            check_runtime(task)
            require(storage.sha(root/'request.json')==task['request_sha256'],'native request changed during fit')
            result_sha=storage.sha(root/'result.json')
            return complete(root,task,config,result_sha)
        except Exception as exc:
            extra={'error_kind':type(exc).__name__}
            if result_sha is not None:
                extra['result_sha256']=result_sha
            storage.write(root/'state.json',phase(task,'audit_failed' if result_sha else 'failed',**extra))
            raise


def recover_audit(root):
    root=Path(root).resolve(strict=True)
    with storage.controller(root):
        task,state,config=load(root)
        require(state['status']=='audit_failed','native audit recovery unavailable')
        return complete(root,task,config,state['result_sha256'])


def checked_evidence(root,task,state,config):
    require(state['status']=='audited','audited native task required')
    require(storage.sha(root/'result.json')==state['result_sha256'] and
            storage.sha(root/'audit.json')==state['audit_sha256'],'native evidence changed')
    result=storage.read(root/'result.json')
    checked=auditor.audit(config,result)
    require(storage.canonical(checked)==storage.canonical(storage.read(root/'audit.json')) and
            storage.sha(root/'result.json')==state['result_sha256'] and
            storage.sha(root/'audit.json')==state['audit_sha256'] and
            storage.sha(root/'request.json')==task['request_sha256'],'native audit recomputation mismatch')
    return state,result,checked


def verify(root):
    root=Path(root).resolve(strict=True)
    with storage.controller(root):
        return checked_evidence(root,*load(root))[0]


def status(root):
    root=Path(root).resolve(strict=True)
    task,state,_=load(root)
    result=dict(state)
    result['observed_status']='locked' if (root/'task.lock').exists() else (
        'interrupted' if state['status']=='running' else state['status'])
    return result


def build(root):
    root=Path(root).resolve(strict=True)
    with storage.controller(root):
        task,state,config=load(root)
        state,result,checked=checked_evidence(root,task,state,config)
        body={'schema':VIEW,'qualification':'native_report_algebra_audit',
              'source':{'task_sha256':task['task_sha256'],'request_sha256':task['request_sha256'],
                        'runner_sha256':task['runner_sha256'],'result_sha256':state['result_sha256'],
                        'audit_sha256':state['audit_sha256']},
              'result':result,'audit':checked,'reserved_callbacks':state['reserved_callbacks'],
              'scope':checked['scope']}
        return storage.seal(body,'view_sha256')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('preview','prepare'):
        p=sub.add_parser(name)
        p.add_argument('--request',type=Path,required=True);p.add_argument('--runner',type=Path,required=True)
        p.add_argument('--timeout',type=int,default=300)
        if name=='prepare':
            p.add_argument('--root',type=Path,required=True);p.add_argument('--expected-task-sha256',required=True)
    for name in ('run','status','verify','recover-audit'):
        sub.add_parser(name).add_argument('--root',type=Path,required=True)
    a=parser.parse_args()
    try:
        if a.command=='preview':
            result=preview(a.request,a.runner,a.timeout)
        elif a.command=='prepare':
            result=prepare(a.request,a.runner,a.root,a.expected_task_sha256,a.timeout)
        else:
            result={'run':run,'status':status,'verify':verify,'recover-audit':recover_audit}[a.command](a.root)
        print(storage.canonical(result).decode('ascii'))
    except Exception as exc:
        parser.exit(1,f'error: {exc}\n')


if __name__=='__main__':
    main()
