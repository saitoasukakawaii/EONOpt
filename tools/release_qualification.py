"""Offline qualification receipt for exact-source CI and native evidence.

No solver dispatch, no automatic publishing of a production release.
"""
import argparse
import csv
import math
from pathlib import Path
import re
import gui_parameters as gp
import gui_view as gui
import inverse_task as storage
import native_periodic_task as periodic
import archive_native_conservation as conservation
import audit_inverse

CORE={'core','optional-backends','integration','dakota-runtime','slurm-runtime','combined-install',
      'eonsim-kernel-derivatives','eonsim-global-stage','cardio-native-inverse',
      'native-multiscale-inverse','cardio-periodic-inverse'}
UPSTREAM={'coupling':'759578de27a6a17992d35442d48110e685c245d3',
          'cardio0d':'01d285332ca03dda19558f3aeb7b230e3ce13f57',
          'cardio1d':'df4f7c765270efc3cefe40e0a614ce08832d5869'}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha_string(x,n=64):
    require(isinstance(x,str) and re.fullmatch(r'[0-9a-f]{'+str(n)+r'}',x),'invalid evidence digest')
    return x


def finite(x):
    require(type(x) in (int,float) and math.isfinite(x),'nonfinite acceptance data')
    return float(x)


def core_gate(report,source):
    sha_string(source,40)
    require(report['source_sha']==source and report['accepted'] is True,'core source or acceptance mismatch')
    require(set(report['results'])==CORE and all(v=='success' for v in report['results'].values()),
            'incomplete exact-source core gate')
    return {'workflow_run':report['workflow_run'],'source_sha':source,'results':report['results']}


def native_rows(folder):
    lookup={}
    with (folder/'fields.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['vessel']!='artery':
                continue
            cell=int(row['cell']);time=finite(float(row['time_s']))
            for ms in (4,12):
                if cell in (0,19) and abs(time-ms/1000.)<=1e-13:
                    key=(ms,cell)
                    require(key not in lookup,'duplicate raw endpoint')
                    lookup[key]=[finite(float(row['pressure_pa'])),finite(float(row['flow_m3_s']))]
    require(set(lookup)=={(ms,cell) for ms in (4,12) for cell in (0,19)},'incomplete raw endpoints')
    return [v for key in sorted(lookup) for v in lookup[key]]


def raw_case(root,row,runner_sha):
    key=sha_string(row['key'])
    receipt=storage.read(root/key/'success.json')
    require(receipt['key']==key and receipt['status']=='success' and
            re.fullmatch(r'attempt-[0-9a-f]{32}',receipt['attempt']),'invalid raw case receipt')
    folder=root/key/receipt['attempt']
    require(storage.sha(folder/'responses.json')==receipt['response_sha256'],'raw response digest')
    require(storage.read(folder/'responses.json')['responses']==row['response']==receipt['responses'],
            'raw response identity')
    require(set(row['raw_sha256'])=={'fields.csv','ledger.csv','interfaces.csv','exchanges.csv','complete.json'},
            'incomplete raw native files')
    for name,digest in row['raw_sha256'].items():
        require(storage.sha(folder/'native'/name)==sha_string(digest),'raw native field hash mismatch')
    require(native_rows(folder/'native')==receipt['responses'],'raw field response mismatch')
    request=storage.read(folder/'request.json')
    require(storage.digest(request)==key and request['deterministic'] is True and
            runner_sha in request['identity_files'].values(),'native request or binary identity mismatch')
    require(set(request['inputs'])=={'graph.eon','coupled_model.py','multiscale_graph.py','audit_multiscale_gui.py'},
            'native staged inputs incomplete')
    for name,item in request['inputs'].items():
        require(storage.sha(folder/name)==sha_string(item['sha256']),'native staged input changed')
    audited=conservation.audit(folder/'native',expected_end=.012)
    stored=gp.read(folder/'native-audit.json')
    require(set(audited)==set(stored) and all(math.isclose(x,finite(stored[k]),rel_tol=2e-8,abs_tol=1e-15)
            for k,x in audited.items()),'native conservation audit mismatch')
    return key,request


def multi_summary(value,source):
    require(value['schema']=='eonopt.synthetic-native-coupled-multi-inverse-acceptance.v1' and
            value['source_sha']==source and value['declared_upstream']==UPSTREAM,'multi source or upstream mismatch')
    require(value['truth']==[.14,.26] and len(value['recovered'])==2 and
            all(abs(finite(x)-y)<=.003 for x,y in zip(value['recovered'],value['truth'])),
            'multi parameter recovery gate')
    require(value['data_rank']==2 and 1<=finite(value['data_jacobian_condition'])<1e5,'multi identifiability gate')
    require(value['truth_solver_calls']==3 and value['total_reserved_model_callbacks']==134 and
            type(value['reported_solver_calls']) is int and 0<value['reported_solver_calls']<=134,'multi budget gate')
    for role in ('training','holdout'):
        require(finite(value[role+'_initial'])>0 and
                0<=finite(value[role+'_final'])<=.05*value[role+'_initial'],'multi objective gate')
    c=value['physical_covariance']
    require(len(c)==2 and all(len(r)==2 for r in c),'multi covariance shape')
    a,b,d,e=map(finite,(c[0][0],c[0][1],c[1][0],c[1][1]))
    require(a>0 and e>0 and math.isclose(b,d,rel_tol=1e-9,abs_tol=1e-15) and a*e>b*d,'multi covariance gate')


def multi_gate(root,source):
    root=Path(root)
    v=storage.verify(storage.read(root/'acceptance.json'),'acceptance_sha256')
    multi_summary(v,source)
    plan=storage.verify(storage.read(root/'job/task.json'),'task_sha256')
    state=storage.verify(storage.read(root/'job/state.json'),'state_sha256')
    require(state['phase']=='audited' and state['stationary'] is True and state['data_rank']==2 and
            state['task_sha256']==plan['task_sha256'] and state['state_sha256']==v['state_sha256'] and
            plan['plan_binding']['plan_sha256']==v['plan_sha256'],'multi archived state identity')
    require(storage.sha(root/'job/run/inverse_report.json')==state['report_sha256'] and
            storage.sha(root/'job/audit.json')==state['audit_file_sha256'],'multi archived audit identity')
    report=storage.read(root/'job/run/inverse_report.json')
    require(report['calibration']['parameters']==v['recovered'] and
            report['actual_solver_calls']==state['actual_solver_calls']==v['reported_solver_calls'],
            'multi report summary identity')
    for summary,raw in [('training_initial','data_objective_initial'),('training_final','data_objective_final'),
                        ('holdout_initial','holdout_initial'),('holdout_final','holdout_final')]:
        require(v[summary]==report[raw],'multi objective identity')
    binary=sha_string(v['runner_sha256'])
    refs=[raw_case(root/'truth',r,binary) for r in v['reference_evidence']]
    cases=[raw_case(root/'job/run/evaluations',r,binary) for r in v['native_evidence']]
    keys=[k for k,_ in cases]
    require(len(refs)==len({k for k,_ in refs})==3 and len(keys)==len(set(keys)) and
            set(keys)=={r['key'] for r in report['evaluation_receipts']},'multi raw evidence coverage')
    problem=storage.read(root/'problem.json')
    require([p['name'] for p in problem['parameters']]==['inlet_R','outlet_R'] and
            [(e['name'],e['role']) for e in problem['experiments']]==[
                ('train_a','train'),('train_b','train'),('holdout','holdout')],
            'multi declared experiment layout')
    require(storage.sha(root/'problem.json')==plan['identity']['problem_sha256'] and
            report['identity']==plan['identity'],'multi frozen problem identity')
    expected={e['name']:e for e in problem['experiments']}
    seen=set()
    for key,request in refs:
        name=request['identity']['configuration_id']
        require(name in expected and name not in seen and request['parameters']==dict(zip(report['names'],v['truth'])),
                'native reference identity')
        seen.add(name)
        static=dict(request);static.pop('parameters')
        require(storage.digest(static)==plan['identity']['runtime_material'][name],
                'native reference material differs from inverse')
        truth=storage.read(root/'truth'/key/'success.json')['responses']
        require(truth==expected[name]['observed'],'native truth observation mismatch')
    require(seen==set(expected),'native reference experiment coverage')
    # Rerun the independent numerical receipt audit after relocation.
    # Original absolute paths stay in the hashed problem; only the known
    # archived model spec paths are supplied explicitly.
    spec_paths={name:root/(name+'.json') for name in expected}
    checked=audit_inverse.audit(root/'problem.json',root/'job/run',archived_specs=spec_paths)
    original=storage.read(root/'job/audit.json')
    for name in ('schema','verified_receipts','unique_evaluations','data_rank','parameter_count','data_rank_relative_threshold','scope'):
        require(checked[name]==original[name],'relocated receipt audit mismatch')
    for name in ('projected_gradient','posterior_inverse_error'):
        require(math.isclose(checked[name],original[name],rel_tol=2e-8,abs_tol=1e-12),
                'relocated numeric audit mismatch')
    require(len(checked['scaled_qr_pivots'])==len(original['scaled_qr_pivots']) and
            all(math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-12)
                for a,b in zip(checked['scaled_qr_pivots'],original['scaled_qr_pivots'])),
            'relocated rank pivot mismatch')
    require(checked['data_rank']==2 and checked['projected_gradient']<=problem['options']['gradient_tolerance'],
            'relocated numerical qualification failed')
    # Recompute the two-column condition and check the archived covariance
    # summary against the independently audited report, not just positivity.
    cols=report['physical_weighted_sensitivity_columns']
    dot=lambda a,b:math.fsum(x*y for x,y in zip(a,b))
    a,b,c=dot(cols[0],cols[0]),dot(cols[0],cols[1]),dot(cols[1],cols[1])
    det=math.fsum((cols[0][i]*cols[1][j]-cols[0][j]*cols[1][i])**2
                  for i in range(len(cols[0])) for j in range(i))
    largest=.5*(a+c+math.hypot(a-c,2*b))
    require(det>0 and largest>0,'relocated data rank gate')
    condition=largest/math.sqrt(det)
    require(math.isclose(condition,v['data_jacobian_condition'],rel_tol=2e-8,abs_tol=1e-12),
            'relocated data condition mismatch')
    for arow,brow in zip(v['physical_covariance'],report['posterior']['covariance']):
        require(len(arow)==len(brow)==2 and all(math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-12)
                 for a,b in zip(arow,brow)),'relocated covariance summary mismatch')
    delivered=storage.verify(storage.read(root/'workflow.json'),'workflow_sha256')
    require(delivered['workflow_sha256']==v['workflow_sha256'],'multi workflow identity')
    return {'acceptance_sha256':v['acceptance_sha256'],'data_rank':2,
            'condition':v['data_jacobian_condition'],'recovered':v['recovered'],
            'native_evaluations':len(keys)}


def periodic_gate(root,source):
    root=Path(root);identity=gp.read(root/'identity.json')
    require(identity['source_sha']==source,'periodic source mismatch')
    job=root/'fit/job'
    state=periodic.verify(job);view=periodic.build(job);result=view['result']
    require(view['source']['task_sha256']==identity['task_sha256'] and
            view['source']['runner_sha256']==identity['runner_sha256'] and result['status']=='stationary' and
            result['data_rank']==result['augmented_rank']==1 and result['covariance_status']=='available',
            'native periodic MAP evidence gate')
    envelope=gui.verify(root/'fit/view-request.json',root/'fit/view.json')
    require(envelope['payload']==view,'native periodic GUI view mismatch')
    key=sha_string(identity['sample_key'])
    base=root/'sample/cache'/key
    receipt=storage.read(base/'success.json')
    require(receipt['key']==key and receipt['status']=='success' and
            re.fullmatch(r'attempt-[0-9a-f]{32}',receipt['attempt']),'sample receipt identity')
    attempt=base/receipt['attempt']
    require(storage.sha(attempt/'responses.json')==receipt['response_sha256'],'sample response hash')
    request=storage.read(attempt/'request.json')
    require(storage.digest(request)==key and request['deterministic'] is True and
            identity['runner_sha256'] in request['identity_files'].values(),
            'sample request or binary identity mismatch')
    require(set(request['inputs'])=={'native_periodic_sample.py','native-request.json'},
            'sample staged inputs incomplete')
    for name,item in request['inputs'].items():
        require(storage.sha(attempt/name)==sha_string(item['sha256']),'sample staged input changed')
    require(storage.sha(attempt/'native-request.json')==view['source']['request_sha256'],
            'sample configuration differs from approved native fit')
    original=gp.read(attempt/'native-request.json')
    for param in original['parameters']:
        param['initial']=request['parameters'][param['name']]
    require(original==gp.read(attempt/'sample-request.json'),'sample point request mismatch')
    values=storage.read(attempt/'responses.json')['responses']
    raw=gp.read(attempt/'sample-report.json')
    require(raw['status']=='sampled_training' and raw['training_model_callbacks']==1 and
            raw['holdout_model_callbacks']==0 and values==receipt['responses']==[
                raw['training_objective'],*[c['objective'] for c in raw['training_costs']]],
            'training-only sample evidence gate')
    return {'task_sha256':identity['task_sha256'],'state_sha256':state['state_sha256'],
            'view_sha256':view['view_sha256'],'sample_key':key}


def qualify(source,core,periodic_root,multi_root):
    body={'schema':'eonopt.release-qualification.v1','source_sha':sha_string(source,40),
          'core':core_gate(storage.read(core),source),'periodic':periodic_gate(periodic_root,source),
          'multi_coupled':multi_gate(multi_root,source),
          'qualified_for_declared_synthetic_scope':True,'production_release_approved':False,
          'outstanding':['actual graphical frontend acceptance','independent real measurement or literature cases',
                         'arbitrary closed-loop hybrid native periodic models','broader platform and operational qualification'],
          'scope':'exact-source CI and archived synthetic evidence integrity/algebra; not authenticated execution or clinical release'}
    return storage.seal(body,'qualification_sha256')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-sha',required=True);p.add_argument('--core-report',type=Path,required=True)
    p.add_argument('--periodic-root',type=Path,required=True);p.add_argument('--multi-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        out=a.output.resolve()
        roots=[a.periodic_root.resolve(),a.multi_root.resolve()]
        require(out!=a.core_report.resolve() and all(out!=r and r not in out.parents for r in roots),
                'qualification output aliases evidence')
        result=qualify(a.source_sha,a.core_report,a.periodic_root,a.multi_root)
        gp.publish(a.output,result)
        print(result['qualification_sha256'])
    except Exception as exc:
        p.exit(1,f'error: {exc}\n')


if __name__=='__main__':
    main()
