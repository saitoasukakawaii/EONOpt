"""EOPT-159A/B: synthetic two-resistance native 0D-1D inverse acceptance.

Inputs are explicitly pinned in the CI job. No patient or literature claim.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
import eonopt_run as runner
import gui_parameters as gp
import gui_inverse_plan as planner
import inverse_task as task
import gui_view as gui
import gui_workflow as workflow

TRUTH=[.14,.26]
INITIAL=[.10,.20]
NAMES=['inlet_R','outlet_R']
BOUNDS=[(.07,.23),(.12,.38)]
CHANNELS=[(f'{quantity}_t{time_ms}_c{cell}',quantity,unit,sigma)
          for time_ms in (4,12) for cell in (0,19)
          for quantity,unit,sigma in [('pressure','Pa',2.),('flow','m^3/s',2e-8)]]
OPTIONS={'budget':60,'iterations':20,'fd_step':.0002,'gradient_tolerance':1e-4}
BOUND=134
UPSTREAM={'coupling':'759578de27a6a17992d35442d48110e685c245d3',
          'cardio0d':'01d285332ca03dda19558f3aeb7b230e3ce13f57',
          'cardio1d':'df4f7c765270efc3cefe40e0a614ce08832d5869'}


def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def write(path,value):
    path.write_bytes(gp.canonical(value)+b'\n')


def native_reaudit(base, receipt, audit_script):
    folder=base/receipt['attempt']
    native=folder/'native'
    raw=subprocess.check_output([sys.executable,'-E','-s',str(audit_script),str(native)],
                                text=True,timeout=30)
    require(json.loads(raw)==gp.read(folder/'native-audit.json'),'native audit changed')
    # Independent reconstruction uses a keyed raw-field table, not the
    # worker's observation routine or archived response JSON.
    lookup={}
    with (native/'fields.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['vessel']!='artery':
                continue
            t=float(row['time_s']);cell=int(row['cell'])
            for ms in (4,12):
                if abs(t-ms/1000.)<=1e-13 and cell in (0,19):
                    key=(ms,cell)
                    require(key not in lookup,'duplicate native observation')
                    lookup[key]=(float(row['pressure_pa']),float(row['flow_m3_s']))
    require(set(lookup)=={(ms,cell) for ms in (4,12) for cell in (0,19)},'native observations incomplete')
    values=[v for key in sorted(lookup) for v in lookup[key]]
    require(values==receipt['responses'],'native raw response mismatch')
    files=('fields.csv','ledger.csv','interfaces.csv','exchanges.csv','complete.json')
    return {'key':receipt['key'],'response':values,'raw_sha256':{f:runner.file_digest(native/f) for f in files}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runner',type=Path,required=True)
    p.add_argument('--coupling-source',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    exe=a.runner.resolve(strict=True)
    upstream=a.coupling_source.resolve(strict=True)
    root=a.root.resolve()
    graph=gp.read(upstream/'examples/multiscale/artery.eon')
    compiler=upstream/'tools/multiscale_graph.py'
    auditor=upstream/'tests/audit_multiscale_gui.py'
    actual=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
    require(actual==UPSTREAM['coupling'],'unexpected coupling revision')
    require(not subprocess.check_output(['git','-C',str(upstream),'status','--porcelain','--untracked-files=no'],
                                        text=True).strip(),'modified coupling source')
    root.mkdir(exist_ok=False)
    cfg={'schema':gp.CONFIG,'parameters':[{'name':name,'quantity':'resistance',
          'unit':'mmHg*s/mL','solver_unit':'mmHg*s/mL','lower':lo,'upper':hi,
          'initial':x,'scale':'linear','prior_mean':x,'prior_sd':1.}
          for name,(lo,hi),x in zip(NAMES,BOUNDS,INITIAL)],
         'responses':[{'name':name,'quantity':quantity,'unit':unit,'solver_unit':unit}
                      for name,quantity,unit,_ in CHANNELS],
         'observations':[]}
    specs=[];bindings=[];truth_receipts=[]
    # Three reference launches outside the declared inverse budget.
    for name,role,source,sink in [('train_a','train',80.,70.),
                                  ('train_b','train',84.,69.),
                                  ('holdout','holdout',82.,71.)]:
        g=json.loads(json.dumps(graph))
        g['settings'].update(duration_s=.012,macro_dt_s=.0004,field_stride=1)
        vessels=[n for n in g['nodes'] if n['id']=='artery' and n['type']=='Vessel1D']
        require(len(vessels)==1,'fixture vessel target mismatch')
        vessels[0]['params']['M']=20
        target=[n for n in g['nodes'] if n['id']=='source' and n['type']=='Pressure']
        require(len(target)==1,'fixture pressure source mismatch')
        target[0]['params']['P']=source
        target=[n for n in g['nodes'] if n['id']=='sink' and n['type']=='Pressure']
        require(len(target)==1,'fixture sink mismatch')
        target[0]['params']['P']=sink
        gpath=root/(name+'.eon')
        write(gpath,g)
        spec={'parameters':NAMES,'responses':[row[0] for row in CHANNELS],'deterministic':True,
              'command':[sys.executable,'-E','-s','coupled_model.py',str(exe)],
              'inputs':{'graph.eon':str(gpath),'coupled_model.py':str(Path(__file__).with_name('coupled_model.py')),
                        'multiscale_graph.py':str(compiler),'audit_multiscale_gui.py':str(auditor)},
              'identity_files':[str(exe)],'timeout_seconds':100,
              'identity':{'solver_revision':UPSTREAM['coupling'],'configuration_id':name,
                          'data_id':name+'-synthetic-truth','environment_id':'pinned-native-coupling-ci','seed':1}}
        spec_path=root/(name+'.json')
        write(spec_path,spec)
        specs.append(spec)
        bindings.append({'name':name,'spec':spec_path.name,'spec_sha256':runner.file_digest(spec_path)})
        rec=runner.run(spec,TRUTH,root/'truth')
        require(not rec['cache_hit'],'new truth must be executed')
        truth_receipts.append(native_reaudit(root/'truth'/rec['key'],rec,auditor))
        cfg['observations'].append({'name':name,'role':role,'responses':[
            {'name':channel,'unit':unit,'value':value,'sigma':sigma}
            for (channel,_,unit,sigma),value in zip(CHANNELS,rec['responses'])]})
    contract=gp.compile_config(cfg,specs)
    request={'schema':planner.REQUEST,'base_contract_sha256':contract['contract_sha256'],
             'bindings':bindings,'options':OPTIONS,'max_model_callbacks':BOUND}
    write(root/'config.json',cfg)
    write(root/'plan-request.json',request)
    plan=planner.from_files(root/'config.json',root/'plan-request.json')
    gp.publish(root/'problem.json',plan['problem'])
    job=root/'job'
    planner.prepare_bound(root/'config.json',root/'plan-request.json',root/'problem.json',job,
                          plan['plan_sha256'],max_total_model_callbacks=BOUND)
    state=task.run(job)
    require(state['phase']=='audited' and state['stationary'] and state['data_rank']==2,
            'coupled inverse did not independently converge with data rank two')
    report=task.read(job/'run/inverse_report.json')
    recovered=report['calibration']['parameters']
    require(len(recovered)==2 and all(abs(x-y)<=.003 for x,y in zip(recovered,TRUTH)),
            'synthetic two-resistance recovery gate')
    for initial,final in [('data_objective_initial','data_objective_final'),('holdout_initial','holdout_final')]:
        require(report[initial]>0 and report[final]<=.05*report[initial],'objective reduction gate')
    require(0<state['actual_solver_calls']<=state['verified_receipts']<=BOUND,'callback gate')
    native=[]
    for key in sorted({r['key'] for r in report['evaluation_receipts']}):
        base=job/'run/evaluations'/key
        receipt=task.read(base/'success.json')
        native.append(native_reaudit(base,receipt,auditor))
    # Rebuild weighted finite-difference columns from raw native CSV
    # observations for every endpoint receipt, without calling the solver.
    raw_by_key={r['key']:r['response'] for r in native}
    config=gp.read(root/'problem.json')
    train=[e for e in config['experiments'] if e['role']=='train']
    records=report['evaluation_receipts']
    columns=[]
    def raw_residual(purpose,point):
        result=[]
        for exp in train:
            keys={r['key'] for r in records if r['experiment']==exp['name'] and
                  r['purpose']==purpose and r['parameters']==point}
            require(len(keys)==1,'missing unique native FD endpoint')
            values=raw_by_key[next(iter(keys))]
            result.extend((v-y)/s for v,y,s in zip(values,exp['observed'],exp['sigma']))
        return result
    for j,(lo,hi) in enumerate(BOUNDS):
        left,right=list(recovered),list(recovered)
        h=OPTIONS['fd_step']*(hi-lo)
        left[j]=max(lo,left[j]-h);right[j]=min(hi,right[j]+h)
        y0,y1=raw_residual('sensitivity_minus',left),raw_residual('sensitivity_plus',right)
        columns.append([(b-a)/(right[j]-left[j]) for a,b in zip(y0,y1)])
    for raw,reported in zip(columns,report['physical_weighted_sensitivity_columns']):
        require(len(raw)==len(reported) and all(math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-8)
                for a,b in zip(raw,reported)),'native Jacobian raw reconstruction mismatch')
    dot=lambda a,b:math.fsum(x*y for x,y in zip(a,b))
    a,b,c=dot(columns[0],columns[0]),dot(columns[0],columns[1]),dot(columns[1],columns[1])
    # Gram determinant from squared 2x2 minors avoids subtracting
    # nearly equal normal-equation products for the data rank check.
    det=math.fsum((columns[0][i]*columns[1][j]-columns[0][j]*columns[1][i])**2
                  for i in range(len(columns[0])) for j in range(i))
    largest=.5*(a+c+math.hypot(a-c,2*b))
    smallest=det/largest
    require(smallest>0 and math.sqrt(largest/smallest)<1e5,'two-parameter data conditioning gate')
    # Priors have sd=1 in both physical resistance coordinates.
    posterior_det=(a+1)*(c+1)-b*b
    require(posterior_det>0,'invalid posterior precision')
    cov=[[(c+1)/posterior_det,-b/posterior_det],[-b/posterior_det,(a+1)/posterior_det]]
    for i in range(2):
        for j in range(2):
            require(math.isclose(cov[i][j],report['posterior']['covariance'][i][j],
                                 rel_tol=2e-7,abs_tol=1e-12),'independent 2x2 covariance mismatch')
    before=(job/'state.json').read_bytes()
    # Audit, repeat run, and view must not dispatch the forward model.
    from unittest.mock import patch
    with patch.object(task,'execute',side_effect=AssertionError('unexpected model dispatch')):
        require(task.verify_task(job)==state and task.run(job)==state,'zero-dispatch replay gate')
        view_request=root/'view-request.json'
        write(view_request,{'schema':gui.REQUEST,'kind':'inverse-task','evidence':{'root':'job'}})
        view=gui.build(view_request,root/'view.json')
        gui.publish(root/'view.json',view)
        write(root/'workflow-request.json',{'schema':workflow.REQUEST,'entries':[{
            'model_id':'native-0d-1d','case_id':'synthetic-two-resistance','kind':'inverse-task',
            'request':'view-request.json','expected_envelope_sha256':view['envelope_sha256']}]})
        delivery=workflow.build(root/'workflow-request.json',root/'workflow.json')
        gui.publish(root/'workflow.json',delivery)
        require(workflow.verify(root/'workflow-request.json',root/'workflow.json')==delivery,'workflow gate')
    require((job/'state.json').read_bytes()==before,'audited task changed')
    body={'schema':'eonopt.synthetic-native-coupled-multi-inverse-acceptance.v1',
          'scope':'pinned synthetic transient 0D-1D two-resistance recovery; not physiological or clinical qualification',
          'declared_upstream':UPSTREAM,'runner_sha256':runner.file_digest(exe),
          'source_sha':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
          'truth_solver_calls':3,'truth':TRUTH,'recovered':recovered,
          'data_rank':2,'data_jacobian_condition':math.sqrt(largest/smallest),
          'physical_covariance':cov,'reported_solver_calls':state['actual_solver_calls'],
          'training_initial':report['data_objective_initial'],'training_final':report['data_objective_final'],
          'holdout_initial':report['holdout_initial'],'holdout_final':report['holdout_final'],
          'state_sha256':state['state_sha256'],'plan_sha256':plan['plan_sha256'],
          'workflow_sha256':delivery['workflow_sha256'],'reference_evidence':truth_receipts,
          'native_evidence':native,'total_reserved_model_callbacks':BOUND}
    write(root/'acceptance.json',dict(body,acceptance_sha256=gp.digest(body)))
    print(json.dumps({'truth':TRUTH,'recovered':recovered,'rank':state['data_rank'],
                      'calls':state['actual_solver_calls'],'workflow':delivery['workflow_sha256']}))


if __name__=='__main__':
    main()
