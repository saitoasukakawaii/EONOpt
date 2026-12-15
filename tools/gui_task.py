"""Unified, explicitly approved optimization task protocol.

Trusted operator descriptor; not a network service or arbitrary executable
intake. Existing numerical and audit controllers retain their own locks and
budget rules. This adapter does not launch commands directly.
"""
import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import subprocess

import gui_inverse_plan as planner
import gui_view as gui
import gui_slurm_task as cluster
import inverse_task as external
import inverse_task_view as external_view
import native_periodic_task as native
import sensitivity_task as sensitivity

DESCRIPTOR='eonopt.gui-task-descriptor.v1'
STATUS='eonopt.gui-task-status.v1'
RESULT='eonopt.gui-task-result.v1'
COMMON={'schema','kind','task_id','root','approval_sha256'}
KINDS={
    cluster.KIND:{'manifest','plan','shards_dir','max_task_attempts','retry_states'},
    'inverse-task':{'config','request','problem','max_total_model_callbacks'},
    'native-periodic':{'request','runner','timeout_seconds','max_total_model_callbacks'},
    'local-sensitivity':{'config','max_total_row_requests'},
}
ACTIONS=('prepare','run','retry','recover-audit','verify','view','run-batch','finalize','submit','harvest','reconcile')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def approved_hash(s):
    return isinstance(s,str) and re.fullmatch(r'[0-9a-f]{64}',s) is not None


def local_path(value,root=False):
    require(isinstance(value,str) and '\x00' not in value and Path(value).is_absolute(),
            'descriptor requires absolute local paths')
    p=Path(value)
    require(not p.is_symlink(),'descriptor path cannot be a symlink')
    if root:
        require(p.parent.is_dir() and (not p.exists() or p.is_dir()) and p!=p.parent,
                'task root must have an existing parent')
    else:
        require(p.is_file(),'registered source missing')
    return p.resolve()


def descriptor(path):
    path=Path(path).resolve(strict=True)
    before=external.sha(path)
    d=gui.read(path,gui.REQUEST_LIMIT)
    require(external.sha(path)==before,'descriptor changed during read')
    require(isinstance(d,dict) and d.get('schema')==DESCRIPTOR and
            isinstance(d.get('kind'),str) and d['kind'] in KINDS and
            set(d)==COMMON|KINDS[d['kind']],'invalid task descriptor')
    require(isinstance(d['task_id'],str) and re.fullmatch(r'[A-Za-z0-9_-]{1,48}',d['task_id']) and
            approved_hash(d['approval_sha256']),'invalid task ID or approval digest')
    kind=d['kind']
    cap=d[{cluster.KIND:'max_task_attempts','local-sensitivity':'max_total_row_requests'}
          .get(kind,'max_total_model_callbacks')]
    require(type(cap) is int and 0<cap<=100000000,'invalid explicit task budget cap')
    file_keys={cluster.KIND:('manifest','plan'),'inverse-task':('config','request','problem'),
               'native-periodic':('request','runner'),
               'local-sensitivity':('config',)}[kind]
    files={k:local_path(d[k]) for k in file_keys}
    root=local_path(d['root'],True)
    require(len(set(files.values()))==len(files) and path not in files.values() and
            all(p!=root and root not in p.parents for p in (path,*files.values())),
            'task root or descriptor aliases a source')
    if d['kind']=='native-periodic':
        timeout=d['timeout_seconds']
        require(type(timeout) is int and 1<=timeout<=3600,'invalid native timeout')
        request=gui.read(files['request'],4*1024*1024)
        budgets=[request[k] for k in ('training_budget','holdout_budget')]
        require(all(type(x) is int and x>0 for x in budgets) and sum(budgets)==cap,
                'native single-attempt cap must equal request budgets')
    value=dict(d,**files,root=root,descriptor_path=path,descriptor_sha256=before)
    if kind==cluster.KIND:
        cluster.register(value)
    if kind=='local-sensitivity':
        config_sha=external.sha(files['config'])
        cfg=gui.read(files['config'],gui.REQUEST_LIMIT)
        require(isinstance(cfg,dict) and cfg.get('schema')==sensitivity.CONFIG and
                set(cfg)=={'schema','task_id','batch_size','workers','max_total_row_requests',*sensitivity.FILES} and
                cfg['task_id']==d['task_id'] and cfg['max_total_row_requests']==cap and
                type(cfg['max_total_row_requests']) is int,
                'sensitivity descriptor/config identity mismatch')
        inputs=[local_path(cfg[k]) for k in sensitivity.FILES]
        require(len(set(inputs))==len(inputs) and path not in inputs and files['config'] not in inputs and
                all(root!=p and root not in p.parents for p in inputs),
                'sensitivity root or descriptor aliases a source')
        require(external.sha(files['config'])==config_sha,'sensitivity config changed during read')
        value['config_sha256']=config_sha
    return value


def lock_path(d):
    root=d['root']
    key=hashlib.sha256(os.path.normcase(str(root)).encode('utf-8')).hexdigest()[:24]
    return root.parent/('.eonopt-gui-task-'+key+'.lock')


@contextmanager
def adapter_lock(d):
    p=lock_path(d)
    try:
        p.mkdir()
    except FileExistsError:
        raise RuntimeError('GUI task adapter locked; inspect owner before manual recovery') from None
    try:
        external.write(p/'owner.json',{'pid':os.getpid()})
        yield
    finally:
        (p/'owner.json').unlink(missing_ok=True)
        p.rmdir()


def unchanged(d):
    require(external.sha(d['descriptor_path'])==d['descriptor_sha256'] and
            not d['root'].is_symlink() and d['root'].resolve()==d['root'],
            'registered descriptor or task root changed')
    if d['kind']=='local-sensitivity':
        require(external.sha(d['config'])==d['config_sha256'],'registered sensitivity config changed')


def match_file(path,expected):
    try:
        return approved_hash(expected) and external.sha(path)==expected
    except OSError:
        return False


def bound_external(d):
    root=d['root']
    task,state=external.load(root)
    binding=task.get('plan_binding',{})
    policy=task.get('execution_policy',{})
    require(binding.get('schema')=='eonopt.inverse-plan-binding.v1' and
            binding.get('plan_sha256')==d['approval_sha256'] and
            policy.get('max_total_model_callbacks')==d['max_total_model_callbacks'] and
            Path(task['problem_path']).resolve()==d['problem'] and
            task['identity']['problem_sha256']==binding['problem_sha256'] and
            match_file(d['problem'],binding['problem_sha256']),
            'prepared external task differs from approved descriptor')
    status=external.status(root)
    require(status['task_sha256']==task['task_sha256'] and status['state_sha256']==state['state_sha256'],
            'external state changed during status')
    budget=status['execution_budget']
    return task,state,status['status'],status['attempt'],{
        'per_attempt':task['max_declared_model_callbacks'],'cap':budget['max_total_model_callbacks'],
        'reserved':budget['reserved_model_callbacks'],'remaining':budget['remaining_model_callbacks'],
        'can_reserve':budget['can_reserve_attempt']},status['audit_recovery_available'],(
            state['stationary'] if status['status']=='audited' else None),(
            state['termination_reason'] if status['status']=='audited' else None)


def bound_native(d):
    root=d['root']
    task,state,_=native.load(root)
    require(task['task_sha256']==d['approval_sha256'] and
            task['reserved_per_attempt']==d['max_total_model_callbacks'] and
            task['timeout_seconds']==d['timeout_seconds'] and
            Path(task['runner_path']).resolve()==d['runner'] and
            match_file(d['request'],task['request_sha256']),
            'prepared native task differs from approved descriptor')
    observed=native.status(root)
    require(observed['state_sha256']==state['state_sha256'],'native state changed during status')
    phase=observed['observed_status']
    recoverable=phase=='audit_failed' and match_file(root/'result.json',state.get('result_sha256'))
    stationary=reason=None
    if phase=='audited':
        if not (match_file(root/'result.json',state.get('result_sha256')) and
                match_file(root/'audit.json',state.get('audit_sha256'))):
            phase='evidence_changed'
        else:
            result=external.read(root/'result.json')
            reason=result['status']
            require(isinstance(reason,str),'invalid native termination status')
            stationary=reason=='stationary'
    cap=task['reserved_per_attempt'];used=state['reserved_callbacks']
    return task,state,phase,int(state['status']!='prepared'),{
        'per_attempt':cap,'cap':cap,'reserved':used,'remaining':cap-used,
        'can_reserve':used==0},recoverable,stationary,reason


def sensitivity_snapshot(d,own_lock=False):
    """Normalize the sensitivity status without conflating budget units."""
    unchanged(d)
    root=d['root'];cap=d['max_total_row_requests']
    observed=None;task=None
    if not root.exists():
        phase='not_prepared';attempt=0;actions=['prepare']
        budget={'cap':cap,'reserved':0,'remaining':cap,
                'accounting':'pending row request upper bound; no refunds'}
        progress=None
    else:
        task=external.verify(external.read(root/'task.json'),'task_sha256')
        require(task['schema']==sensitivity.TASK and task['task_sha256']==d['approval_sha256'] and
                task['config_sha256']==d['config_sha256'] and task['task_id']==d['task_id'] and
                task['max_total_row_requests']==cap,'prepared sensitivity task differs from approved descriptor')
        observed=sensitivity.status(root)
        external.verify(observed,'status_sha256')
        require(observed['schema']==sensitivity.STATUS and observed['kind']=='local-sensitivity' and
                observed['task_id']==d['task_id'] and observed['task_sha256']==task['task_sha256'] and
                observed['budget']['cap']==cap,'sensitivity status identity mismatch')
        phase=observed['status'];attempt=observed['attempt'];budget=dict(observed['budget'])
        actions=list(observed['allowed_actions'])
        progress={k:observed[k] for k in ('method','expected_rows','accepted_rows','missing_rows',
                                           'pending_batches','shards_sha256')}
    if not own_lock and lock_path(d).exists():
        phase='locked';actions=[]
    budget['unit']='row_requests'
    body={'schema':STATUS,'kind':d['kind'],'task_id':d['task_id'],
          'descriptor_sha256':d['descriptor_sha256'],'approval_sha256':d['approval_sha256'],
          'config_sha256':d['config_sha256'],
          'task_sha256':None if task is None else task['task_sha256'],
          'state_sha256':None if observed is None else observed['state_sha256'],
          'backend_status_sha256':None if observed is None else observed['status_sha256'],
          'status':phase,'attempt':attempt,'budget':budget,'allowed_actions':actions,
          'stationary':None,'termination_reason':None,'progress':progress,
          'scope':'quick local sensitivity status; reservations are row requests, not physical launches or statistical convergence'}
    return external.seal(body,'status_sha256')


def snapshot(d,own_lock=False):
    if d['kind']==cluster.KIND:
        unchanged(d)
        value=cluster.snapshot(d,not own_lock and lock_path(d).exists(),STATUS)
        unchanged(d)
        return value
    if d['kind']=='local-sensitivity':
        return sensitivity_snapshot(d,own_lock)
    unchanged(d)
    cap=d['max_total_model_callbacks']
    if not d['root'].exists():
        task=state=None
        phase='not_prepared';attempt=0;recoverable=False;stationary=reason=None
        budget={'per_attempt':None,'cap':cap,'reserved':0,'remaining':cap,'can_reserve':None}
    else:
        task,state,phase,attempt,budget,recoverable,stationary,reason=(
            bound_external(d) if d['kind']=='inverse-task' else bound_native(d))
    if not own_lock and lock_path(d).exists():
        phase='locked';recoverable=False;stationary=reason=None
    actions=[]
    if phase=='not_prepared':
        actions=['prepare']
    elif phase=='prepared' and budget['can_reserve']:
        actions=['run']
    elif phase in ('execution_failed','interrupted') and d['kind']=='inverse-task' and budget['can_reserve']:
        actions=['retry']
    elif phase=='audit_failed' and recoverable:
        actions=['recover-audit']
    elif phase=='audited':
        actions=['verify','view']
    body={'schema':STATUS,'kind':d['kind'],'task_id':d['task_id'],
          'descriptor_sha256':d['descriptor_sha256'],'approval_sha256':d['approval_sha256'],
          'task_sha256':None if task is None else task['task_sha256'],
          'state_sha256':None if state is None else state['state_sha256'],
          'status':phase,'attempt':attempt,'budget':budget,'allowed_actions':actions,
          'stationary':stationary,'termination_reason':reason,
          'scope':'quick local status and conservative reservations; not fresh numerical audit or process liveness'}
    return external.seal(body,'status_sha256')


def status(path):
    return snapshot(descriptor(path))


def operate_sensitivity(d,action,before,index):
    root=d['root'];batch_report=None;payload=None
    if action=='prepare':
        sensitivity.prepare(d['config'],root,d['approval_sha256'])
        after=snapshot(d,own_lock=True)
        require(after['status']=='prepared' and after['attempt']==0 and
                after['budget']['reserved']==0 and after['progress']['accepted_rows']==0,
                'sensitivity prepare state mismatch')
    else:
        # Use the original backend status token. The underlying controller
        # rechecks it under its own lock before any reservation or dispatch.
        result=sensitivity.operate(root,action,before['backend_status_sha256'],index)
        external.verify(result,'result_sha256')
        require(result['schema']=='eonopt.sensitivity-task-result.v1' and result['action']==action,
                'sensitivity action result identity mismatch')
        after=snapshot(d,own_lock=True)
        require(result['status']['status_sha256']==after['backend_status_sha256'],
                'sensitivity status changed after action')
        if action=='run-batch':
            matches=[b for b in before['progress']['pending_batches'] if b['index']==index and b['can_reserve']]
            require(len(matches)==1,'batch absent or reservation exhausted')
            batch_report=result['payload']
            require(batch_report['batch_sha256']==matches[0]['batch_sha256'] and
                    after['attempt']==before['attempt']+1 and
                    after['budget']['reserved']==before['budget']['reserved']+matches[0]['missing_rows'] and
                    after['progress']['accepted_rows']==before['progress']['accepted_rows']+batch_report['accepted_rows'],
                    'sensitivity batch accounting mismatch')
        else:
            require(after['attempt']==before['attempt'] and after['budget']==before['budget'] and
                    after['progress']==before['progress'],'statistical audit changed campaign reservation or responses')
            if action=='finalize':
                require(after['status']=='finalized','sensitivity finalization state mismatch')
            else:
                require(after==before,'sensitivity task changed during read-only audit')
            if action in ('finalize','view'):
                payload=result['payload']
                external.verify(payload,'envelope_sha256')
                require(payload['schema']==gui.SCHEMA and payload['kind']=='sensitivity' and
                        payload['payload']['design']['method']==after['progress']['method'] and
                        payload['payload']['design']['row_count']==after['progress']['expected_rows'],
                        'sensitivity view identity mismatch')
                external.verify(payload['payload'],'view_sha256')
            else:
                require(result['payload'] is None,'unexpected verify payload')
    body={'schema':RESULT,'action':action,'status':after,'view':payload,'batch_report':batch_report}
    result=external.seal(body,'result_sha256')
    require(len(gui.canonical(result))+1<=gui.VIEW_LIMIT,'GUI task response byte limit')
    return result


def operate(path,action,expected_status_sha256,index=None,job_id=None):
    require((action=='reconcile' and isinstance(job_id,str) and re.fullmatch(r'[0-9]+',job_id))
            or (action!='reconcile' and job_id is None),'job ID required only for reconciliation')
    require(action in ACTIONS and approved_hash(expected_status_sha256) and
            ((action=='run-batch' and type(index) is int and index>=0) or
             (action!='run-batch' and index is None)),'invalid action, batch index or status approval')
    d=descriptor(path)
    with adapter_lock(d):
        before=snapshot(d,own_lock=True)
        require(before['status_sha256']==expected_status_sha256,'stale task status; refresh before action')
        require(action in before['allowed_actions'],'task status or reservation blocks requested action')
        if d['kind']==cluster.KIND:
            report=cluster.operate(d,action,before,job_id)
            try:
                after=snapshot(d,own_lock=True)
            except (OSError,subprocess.SubprocessError):
                # Preserve the durable job receipt when accounting is unavailable.
                after=None
            result=external.seal({'schema':RESULT,'action':action,'status':after,
                                  'refresh_required':after is None,
                                  'view':None,'scheduler_report':report},'result_sha256')
            require(len(gui.canonical(result))+1<=gui.VIEW_LIMIT,'GUI task response byte limit')
            return result
        if d['kind']=='local-sensitivity':
            return operate_sensitivity(d,action,before,index)
        root=d['root'];kind=d['kind'];payload=None
        if action=='prepare':
            if kind=='inverse-task':
                planner.prepare_bound(d['config'],d['request'],d['problem'],root,d['approval_sha256'],
                                      max_total_model_callbacks=d['max_total_model_callbacks'])
            else:
                native.prepare(d['request'],d['runner'],root,d['approval_sha256'],d['timeout_seconds'])
        elif action in ('run','retry'):
            if kind=='inverse-task':
                external.run(root,retry=action=='retry')
            else:
                native.run(root)
        elif action=='recover-audit':
            (external.recover_audit if kind=='inverse-task' else native.recover_audit)(root)
        elif action=='verify':
            (external.verify_task if kind=='inverse-task' else native.verify)(root)
        else:
            raw=(external_view.build if kind=='inverse-task' else native.build)(root)
            payload=gui.envelope(kind,raw)
            require(raw['source']['task_sha256']==before['task_sha256'],'view task identity mismatch')
        after=snapshot(d,own_lock=True)
        if action=='prepare':
            require(after['status']=='prepared' and after['attempt']==0,'prepare state mismatch')
        elif action in ('run','retry'):
            require(after['status']=='audited' and after['attempt']==before['attempt']+1 and
                    after['budget']['reserved']==before['budget']['reserved']+before['budget']['per_attempt'],
                    'execution reservation or completion mismatch')
        elif action=='recover-audit':
            require(after['status']=='audited' and after['attempt']==before['attempt'] and
                    after['budget']==before['budget'],'audit recovery changed execution reservation')
        else:
            require(after==before,'task changed during read-only audit')
        body={'schema':RESULT,'action':action,'status':after,'view':payload}
        result=external.seal(body,'result_sha256')
        require(len(gui.canonical(result))+1<=gui.VIEW_LIMIT,'GUI task response byte limit')
        return result


def capabilities():
    return {'descriptor_schema':DESCRIPTOR,'status_schema':STATUS,'result_schema':RESULT,
            'kinds':sorted(KINDS),'actions':list(ACTIONS),'trusted_local_only':True,
            'native_retry_in_same_root':False,'supports_background_execution':False,
            'budget_units':{'inverse-task':'model_callbacks','native-periodic':'model_callbacks',
                            'local-sensitivity':'row_requests',cluster.KIND:'array_task_attempts'},
            'scheduler_kinds':[cluster.KIND],'job_id_required_for':['reconcile'],
            'batch_index_required_for':['run-batch']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('capabilities')
    s=sub.add_parser('slurm-approval');s.add_argument('--descriptor',type=Path,required=True)
    s=sub.add_parser('status');s.add_argument('--descriptor',type=Path,required=True)
    s=sub.add_parser('action');s.add_argument('--descriptor',type=Path,required=True)
    s.add_argument('--action',choices=ACTIONS,required=True)
    s.add_argument('--expected-status-sha256',required=True)
    s.add_argument('--batch-index',type=int)
    s.add_argument('--job-id')
    a=parser.parse_args()
    try:
        if a.command=='slurm-approval':
            d=descriptor(a.descriptor)
            require(d['kind']==cluster.KIND,'Slurm descriptor required')
            value=cluster.approval(d)
        elif a.command=='capabilities':
            value=capabilities()
        elif a.command=='status':
            value=status(a.descriptor)
        else:
            value=operate(a.descriptor,a.action,a.expected_status_sha256,a.batch_index,a.job_id)
        print(gui.canonical(value).decode('ascii'))
    except Exception as exc:
        parser.exit(1,f'error: {exc}\n')


if __name__=='__main__':
    main()
