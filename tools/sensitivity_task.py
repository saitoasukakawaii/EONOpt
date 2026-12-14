"""Approved, persistent local Sobol/Morris campaign over the existing workers.

Trusted operator inputs and one cooperating controller per root. Reservations
count pending design rows (an upper bound on worker requests), not measured
physical launches. No automatic retry, scheduler or numerical kernel here.
"""
import argparse
from pathlib import Path
import re

import collect_design_responses as collection
import design_receipts as dr
import gui_view as gui
import inverse_task as storage
import local_sensitivity as local
import sensitivity_batches as batches
import sensitivity_delivery as delivery
import sensitivity_view as view

TASK='eonopt.sensitivity-task.v1'
STATE='eonopt.sensitivity-task-state.v1'
STATUS='eonopt.sensitivity-task-status.v1'
CONFIG='eonopt.sensitivity-task-config.v1'
FILES=('cli','space','manifest','plan','spec')
RUNTIME=('sensitivity_task.py','local_sensitivity.py','eonopt_run.py',
         'design_receipts.py','collect_design_responses.py','sensitivity_batches.py',
         'sensitivity_delivery.py','sensitivity_view.py','sensitivity_audit.py',
         'sensitivity_reference.py','sensitivity_uncertainty.py','gui_view.py','inverse_task.py')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def runtime():
    return {name:storage.sha(Path(__file__).with_name(name)) for name in RUNTIME}


def read_inputs(files):
    space=dr.bounded_read(files['space'])
    manifest,plan,spec=(collection.read_json(files[k]) for k in ('manifest','plan','spec'))
    collection.collect(manifest,plan,[])
    require(dr.digest(space)==manifest['space_sha256'] and
            storage.sha(files['cli'])==manifest['cli_sha256'],'design space or binary mismatch')
    require(spec.get('responses')==[v['name'] for v in plan['outputs']],
            'solver response order mismatch')
    return space,manifest,plan,spec


def preview(config):
    config=Path(config).resolve(strict=True)
    raw=dr.bounded_read(config)
    cfg=dr.parse(raw)
    require(isinstance(cfg,dict) and set(cfg)=={'schema','task_id','batch_size','workers',
            'max_total_row_requests',*FILES} and cfg['schema']==CONFIG,'invalid sensitivity task config')
    require(isinstance(cfg['task_id'],str) and re.fullmatch('[A-Za-z0-9_-]{1,48}',cfg['task_id']),
            'invalid task ID')
    files={}
    for k in FILES:
        p=Path(cfg[k])
        require(p.is_absolute() and p.is_file() and not p.is_symlink(),'absolute trusted source file required')
        files[k]=str(p.resolve(strict=True))
    require(len(set(files.values()))==len(FILES) and str(config) not in files.values(),'aliased source files')
    pins={k:storage.sha(p) for k,p in files.items()}
    space,m,p,s=read_inputs(files)
    n=len(m['row_ids'])
    size,workers,cap=(cfg[k] for k in ('batch_size','workers','max_total_row_requests'))
    require(type(size) is int and 1<=size<=batches.MAX_BATCH_ROWS and
            type(workers) is int and 1<=workers<=local.MAX_WORKERS and
            type(cap) is int and n<=cap<=100000000,'invalid batch, workers or row request cap')
    evaluation,_,_=local.evaluation_identity(s,m)
    require(evaluation==p['evaluation_sha256'],'evaluation identity mismatch')
    # Native design generation is not a physical solve.
    fresh=dr.create_manifest(Path(files['cli']),space,m['method'],m['count'],m['seed'],m['levels'])
    require(dr.canonical(fresh)==dr.canonical(m),'native design mismatch')
    require({k:storage.sha(v) for k,v in files.items()}==pins and storage.sha(config)==dr.digest(raw),
            'source changed during preflight')
    body={'schema':TASK,'task_id':cfg['task_id'],'config_sha256':dr.digest(raw),
          'files':files,'file_sha256':pins,'runtime':runtime(),
          'method':m['method'],'design_sha256':m['design_sha256'],
          'collection_sha256':p['collection_sha256'],'evaluation_sha256':evaluation,
          'row_count':n,'batch_size':size,'workers':workers,'max_total_row_requests':cap}
    return storage.seal(body,'task_sha256')


def sealed_state(task,phase,attempt,reserved,**extra):
    return storage.seal({'schema':STATE,'task_sha256':task['task_sha256'],'phase':phase,
                         'attempt':attempt,'reserved_row_requests':reserved,**extra},'state_sha256')


def prepare(config,root,expected):
    root=Path(root).resolve()
    task=preview(config)
    require(task['task_sha256']==expected,'approved task digest mismatch')
    inputs=[Path(config).resolve(),*[Path(p) for p in task['files'].values()]]
    require(all(root!=p and root not in p.parents for p in inputs),'task root aliases a source')
    root.mkdir(exist_ok=False)
    (root/'shards').mkdir()
    storage.write(root/'task.json',task)
    storage.write(root/'state.json',sealed_state(task,'prepared',0,0))
    return task


def load(root):
    task=storage.verify(storage.read(root/'task.json'),'task_sha256')
    state=storage.verify(storage.read(root/'state.json'),'state_sha256')
    require(task['schema']==TASK and state['schema']==STATE and state['task_sha256']==task['task_sha256'] and
            state['phase'] in ('prepared','running','partial','batch_failed','finalized'),
            'invalid campaign state')
    reserved,attempt=state['reserved_row_requests'],state['attempt']
    require(type(reserved) is int and type(attempt) is int and
            0<=attempt<=reserved<=task['max_total_row_requests'],'invalid campaign reservation')
    require(task['runtime']==runtime(),'controller source changed; preserve original runtime')
    files=task['files']
    require({k:storage.sha(v) for k,v in files.items()}==task['file_sha256'],'approved source changed')
    space,m,p,s=read_inputs(files)
    require(m['design_sha256']==task['design_sha256'] and p['collection_sha256']==task['collection_sha256'] and
            p['evaluation_sha256']==task['evaluation_sha256'] and len(m['row_ids'])==task['row_count'],
            'approved design or plan changed')
    return task,state,space,m,p,s


def collect(root,m,p):
    paths=batches.shard_paths([],root/'shards')
    # Include values/bytes in the optimistic status token, not just row IDs.
    pins=[{'name':path.name,'sha256':storage.sha(path)} for path in paths]
    c,_=collection.collect(m,p,collection.read_shards(paths))
    require(paths==batches.shard_paths([],root/'shards') and
            pins==[{'name':path.name,'sha256':storage.sha(path)} for path in paths],
            'shards changed during status; refresh')
    return c,dr.digest(dr.canonical(pins)),paths


def status_from(root,task,state,m,p,own_lock=False):
    c,shards_sha,_=collect(root,m,p)
    require(storage.read(root/'state.json')==state,'campaign state changed during status; refresh')
    missing=set(c['missing_row_ids'])
    cap=task['max_total_row_requests'];reserved=state['reserved_row_requests'];remaining=cap-reserved
    size=task['batch_size']
    pending=[]
    for i in range((task['row_count']+size-1)//size):
        lo,hi=batches.interval(m,size,i)
        count=sum(key in missing for key in m['row_ids'][lo:hi])
        if count:
            batch=batches.signed_batch(batches.batch_body(m,p,size,i,missing))
            pending.append({'index':i,'missing_rows':count,'batch_sha256':batch['batch_sha256'],
                            'can_reserve':count<=remaining})
    phase=state['phase']
    locked=(not own_lock and (root/'task.lock').exists()) or (root/'shards/.local-execution.lock').exists()
    if locked:
        phase='locked'
    elif phase=='finalized':
        try:
            good=(c['complete'] and c['responses_sha256']==state['responses_sha256'] and
                  shards_sha==state['shards_sha256'] and
                  storage.sha(root/'delivery.json')==state['delivery_file_sha256'])
        except (KeyError,OSError):
            good=False
        phase='finalized' if good else 'evidence_changed'
    elif c['complete']:
        # All immutable shards may have landed just before interruption.
        # Explicit finalization must not require another model dispatch.
        phase='ready_to_finalize'
    elif phase=='running':
        phase='interrupted'
    elif reserved and phase!='batch_failed':
        phase='partial'
    allowed=[]
    if phase=='ready_to_finalize':
        allowed=['finalize']
    elif phase=='finalized':
        allowed=['verify','view']
    elif phase in ('prepared','partial','batch_failed','interrupted') and any(x['can_reserve'] for x in pending):
        allowed=['run-batch']
    result={'schema':STATUS,'kind':'local-sensitivity','task_id':task['task_id'],
            'task_sha256':task['task_sha256'],'state_sha256':state['state_sha256'],
            'status':phase,'method':task['method'],'attempt':state['attempt'],
            'expected_rows':c['expected'],'accepted_rows':c['received'],'missing_rows':len(missing),
            'pending_batches':pending,'shards_sha256':shards_sha,
            'budget':{'cap':cap,'reserved':reserved,'remaining':remaining,
                      'accounting':'pending row request upper bound; no refunds'},
            'allowed_actions':allowed,'scope':'trusted local collection; not a fresh physical audit or process liveness'}
    return storage.seal(result,'status_sha256')


def status(root):
    root=Path(root).resolve(strict=True)
    task,state,_,m,p,_=load(root)
    return status_from(root,task,state,m,p)


def operate(root,action,expected,index=None):
    root=Path(root).resolve(strict=True)
    require(action in ('run-batch','finalize','verify','view') and
            ((action=='run-batch' and type(index) is int) or (action!='run-batch' and index is None)),
            'invalid action or batch index')
    with storage.controller(root):
        task,state,space,m,p,s=load(root)
        before=status_from(root,task,state,m,p,own_lock=True)
        require(expected==before['status_sha256'],'stale campaign status; refresh')
        require(action in before['allowed_actions'],'campaign state or budget blocks action')
        payload=None
        if action=='run-batch':
            matches=[b for b in before['pending_batches'] if b['index']==index and b['can_reserve']]
            require(len(matches)==1,'batch absent or reservation exhausted')
            evaluation,_,_=local.evaluation_identity(s,m)
            require(evaluation==task['evaluation_sha256'],'evaluation runtime changed')
            reserve=matches[0]['missing_rows'];attempt=state['attempt']+1
            total=state['reserved_row_requests']+reserve
            # Persist the full reservation before dispatch. Failures and
            # interrupted attempts never refund it.
            batch_sha=matches[0]['batch_sha256']
            storage.write(root/'state.json',sealed_state(task,'running',attempt,total,batch_index=index,
                          batch_sha256=batch_sha))
            try:
                report=local.execute(s,m,p,root/'cache',root/'shards',task['batch_size'],index,task['workers'],
                                     expected_batch_sha256=batch_sha)
                require(report['batch_sha256']==batch_sha and report['pending_at_start']==reserve and
                        report['unique_requests']<=reserve,
                        'batch dispatch count changed')
                phase='partial' if report['complete'] else 'batch_failed'
                storage.write(root/'state.json',sealed_state(task,phase,attempt,total,
                              batch_index=index,batch_sha256=batch_sha,last_batch=report))
                payload=report
            except Exception as exc:
                storage.write(root/'state.json',sealed_state(task,'batch_failed',attempt,total,
                              batch_index=index,batch_sha256=batch_sha,error_kind=type(exc).__name__))
                raise
        elif action=='finalize':
            c,shards_sha,paths=collect(root,m,p)
            receipt=delivery.finalize(Path(task['files']['cli']),space,m,p,collection.read_shards(paths))
            # The independent statistical auditor must succeed before
            # publication. It does not call a physical solver.
            audited=view.build(space,m,p,collection.read_shards(paths),receipt)
            require(collect(root,m,p)[1]==shards_sha,'shards changed during finalization')
            # Same bytes may be recovered after interruption between
            # delivery publication and the final state write.
            batches.publish_shard(root/'delivery.json',receipt)
            storage.write(root/'state.json',sealed_state(task,'finalized',state['attempt'],
                          state['reserved_row_requests'],responses_sha256=c['responses_sha256'],
                          shards_sha256=shards_sha,delivery_file_sha256=storage.sha(root/'delivery.json')))
            payload=gui.envelope('sensitivity',audited)
        else:
            c,shards_sha,paths=collect(root,m,p)
            receipt=collection.read_json(root/'delivery.json')
            audited=view.build(space,m,p,collection.read_shards(paths),receipt)
            require(collect(root,m,p)[1]==shards_sha and
                    storage.sha(root/'delivery.json')==state['delivery_file_sha256'],
                    'evidence changed during replay')
            if action=='view':
                payload=gui.envelope('sensitivity',audited)
        after_task,after_state,_,am,ap,_=load(root)
        after=status_from(root,after_task,after_state,am,ap,own_lock=True)
        if action in ('verify','view'):
            require(after==before,'campaign changed during read-only audit')
        result=storage.seal({'schema':'eonopt.sensitivity-task-result.v1','action':action,
                             'status':after,'payload':payload},'result_sha256')
        require(len(gui.canonical(result))+1<=gui.VIEW_LIMIT,'result byte limit')
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('preview','prepare'):
        p=sub.add_parser(name);p.add_argument('--config',type=Path,required=True)
        if name=='prepare':
            p.add_argument('--root',type=Path,required=True)
            p.add_argument('--expected-task-sha256',required=True)
    for name in ('status','action'):
        p=sub.add_parser(name);p.add_argument('--root',type=Path,required=True)
        if name=='action':
            p.add_argument('--action',choices=('run-batch','finalize','verify','view'),required=True)
            p.add_argument('--expected-status-sha256',required=True)
            p.add_argument('--batch-index',type=int)
    a=parser.parse_args()
    try:
        if a.command=='preview':
            value=preview(a.config)
        elif a.command=='prepare':
            value=prepare(a.config,a.root,a.expected_task_sha256)
        elif a.command=='status':
            value=status(a.root)
        else:
            value=operate(a.root,a.action,a.expected_status_sha256,a.batch_index)
        print(gui.canonical(value).decode('ascii'))
    except Exception as exc:
        parser.exit(1,f'error: {exc}\n')


if __name__=='__main__':
    main()
