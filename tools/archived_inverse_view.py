"""Read-only view of relocated, independently auditable inverse receipts.

An archived task is not an executable task. Original absolute paths and
runtime identity fields are retained as evidence, never resolved for dispatch.
"""
import argparse
import math
from pathlib import Path
import re
import audit_inverse
import inverse_task as task
import inverse_task_view as view
import gui_view as gui

SCHEMA='eonopt.archived-inverse-view.v1'


def require(ok,message):
    if not ok:
        raise ValueError(message)


def bound(path,digest):
    require(task.sha(path)==digest,'archived evidence hash mismatch')
    value=task.read(path)
    require(task.sha(path)==digest,'archived evidence changed during read')
    return value


def compare_audit(checked,stored):
    require(set(checked)==set(stored),'archived audit fields mismatch')
    for name in checked:
        if name in ('projected_gradient','posterior_inverse_error'):
            a,b=checked[name],stored[name]
            require(type(b) in (int,float) and math.isfinite(b) and
                    math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-12),'archived audit numeric mismatch')
        elif name=='scaled_qr_pivots':
            a,b=checked[name],stored[name]
            require(isinstance(b,list) and len(a)==len(b) and all(
                type(y) in (int,float) and math.isfinite(y) and
                math.isclose(x,y,rel_tol=2e-8,abs_tol=1e-12)
                for x,y in zip(a,b)),'archived audit rank pivots mismatch')
        else:
            require(checked[name]==stored[name],'archived audit discrete mismatch')


def build(root,problem,specs):
    root=Path(root).resolve(strict=True)
    problem=Path(problem).resolve(strict=True)
    require(root.is_dir() and problem.is_file(),'archived task or problem missing')
    require(isinstance(specs,dict) and 1<=len(specs)<=64,'archived spec map required')
    specs={name:Path(path).resolve(strict=True) for name,path in specs.items()}
    require(len(set(specs.values()))==len(specs) and problem not in specs.values(),
            'archived spec path aliases')
    # An offline copy must be quiescent. Do not create even a transient
    # lock in the archive; immutable evidence is a caller requirement.
    require(not (root/'task.lock').exists() and not (root/'run/controller.lock').exists(),
            'archived task is locked')
    plan,state=task.load(root)
    require(state['phase']=='audited' and state['attempt']>0,'completed archived audit required')
    config=bound(problem,plan['identity']['problem_sha256'])
    require(config['schema']==1 and config['parameters']==plan['parameters'] and
            config['options']==plan['options'],'archived problem layout mismatch')
    identity=plan['identity']
    names=[e['name'] for e in config['experiments']]
    require(len(names)==len(set(names)) and set(names)==set(specs)==set(identity['specs'])==
            set(identity['runtime_material']),'archived spec identity layout mismatch')
    layouts=[]
    for e in config['experiments']:
        spec=bound(specs[e['name']],identity['specs'][e['name']])
        layouts.append({'name':e['name'],'role':e['role'],'responses':spec['responses']})
    require(layouts==plan['experiments'],'archived model layout mismatch')
    ntrain=sum(e['role']=='train' for e in layouts)
    nholdout=sum(e['role']=='holdout' for e in layouts)
    n=len(plan['parameters'])
    require(ntrain>0 and nholdout>0 and ntrain+nholdout==len(layouts),'archived roles mismatch')
    budget=(config['options']['budget']+2+2*n)*ntrain+2*nholdout
    require(type(budget) is int and budget>0 and plan['max_declared_model_callbacks']==budget,
            'archived callback budget mismatch')
    if 'plan_binding' in plan:
        binding=plan['plan_binding']
        require(binding['schema']=='eonopt.inverse-plan-binding.v1' and
                binding['problem_sha256']==identity['problem_sha256'] and
                binding['specs']==identity['specs'] and
                binding['max_declared_model_callbacks']==budget<=binding['max_model_callbacks'],
                'archived approved plan identity mismatch')
    report_path=root/'run/inverse_report.json'
    report=bound(report_path,state['report_sha256'])
    stored=bound(root/'audit.json',state['audit_file_sha256'])
    checked=audit_inverse.audit(problem,root/'run',archived_specs=specs)
    compare_audit(checked,stored)
    # Preserve the exact frozen state identity. Recomputed rank and
    # stationarity must also agree, including across a tolerance boundary.
    expected=task.completed_state(plan,state['attempt'],report,stored,
                                  state['report_sha256'],state['audit_file_sha256'])
    require(task.canonical(expected)==task.canonical(state),'archived completion mismatch')
    stationary=(report['calibration']['reason']=='converged' and
                checked['projected_gradient']<=config['options']['gradient_tolerance'])
    require(stationary==state['stationary'],'archived stationarity mismatch')

    def read_responses(rec):
        key=rec['key']
        require(re.fullmatch(r'[0-9a-f]{64}',key),'invalid archived receipt key')
        folder=root/'run/evaluations'/key
        receipt=task.read(folder/'success.json')
        require(receipt['key']==key and receipt['status']=='success' and
                re.fullmatch(r'attempt-[0-9a-f]{32}',receipt['attempt']),'invalid archived receipt')
        raw=bound(folder/receipt['attempt']/'responses.json',receipt['response_sha256'])['responses']
        require(raw==receipt['responses'],'archived response changed')
        return raw
    payload=view.assemble(plan,state,report,stored,config,read_responses)
    payload.pop('view_sha256')
    payload['schema']=SCHEMA
    payload['qualification']='relocated_receipt_and_finite_difference_audit'
    payload['source']['problem_sha256']=identity['problem_sha256']
    payload['source']['specs']=identity['specs']
    payload['archive_replay']={'data_rank':checked['data_rank'],
                               'projected_gradient':checked['projected_gradient'],
                               'posterior_inverse_error':checked['posterior_inverse_error'],
                               'verified_receipts':checked['verified_receipts'],
                               'runtime_preflight_performed':False}
    payload['scope']='trusted immutable relocated receipts; original runtime not revalidated; schema-1 units unspecified; not an authenticated execution or clinical certificate'
    require(task.sha(problem)==identity['problem_sha256'] and
            all(task.sha(specs[k])==v for k,v in identity['specs'].items()) and
            task.sha(report_path)==state['report_sha256'] and
            task.sha(root/'audit.json')==state['audit_file_sha256'] and
            task.load(root)==(plan,state) and
            not (root/'task.lock').exists() and not (root/'run/controller.lock').exists(),
            'archived evidence changed during replay')
    result=task.seal(payload,'view_sha256')
    require(len(task.canonical(result))+1<=gui.VIEW_LIMIT,'archived view byte limit')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('build','verify'):
        s=sub.add_parser(name)
        s.add_argument('--request',type=Path,required=True)
        s.add_argument('--view',type=Path,required=True)
    a=p.parse_args()
    try:
        kind,args=gui.resolve_request(a.request,a.view)
        require(kind=='archived-inverse','archived inverse request required')
        value=gui.envelope(kind,build(**args))
        if a.command=='build':
            gui.publish(a.view,value)
        else:
            require(gui.canonical(gui.read(a.view,gui.VIEW_LIMIT))==gui.canonical(value),
                    'archived view differs from recomputed evidence')
        print(value['envelope_sha256'])
    except Exception as exc:
        p.exit(1,f'error: {exc}\n')


if __name__=='__main__':
    main()
