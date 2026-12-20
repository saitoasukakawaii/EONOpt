"""Exercise installed workbench outside the source checkout and move its prefix."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def gate(ok,message):
    if not ok:
        raise RuntimeError(message)


def main():
    if len(sys.argv)!=2:
        raise SystemExit("usage: test_installed_workbench.py installed-tools-directory")
    source=Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="eonopt relocated ") as d:
        root=Path(d);tools=root/"relocated tools"
        shutil.copytree(source,tools)
        work=root/"experiment";work.mkdir()
        layout = Path(__file__).resolve().with_name("test_workbench_layout.py")
        subprocess.run([sys.executable, "-I", "-S", "-B", str(layout), "--installed", str(tools)],
                       cwd=work, check=True)
        model=work/"model.py"
        model.write_text("import json,sys\nx=json.load(open('parameters.json'))['x']\n"
                         "json.dump({'responses':[x*float(sys.argv[1])]},open('responses.json','w'))\n",encoding="utf-8")
        def write(name,value):
            (work/name).write_text(json.dumps(value),encoding="utf-8")
        experiments=[]
        for role,factor in (("train",2),("holdout",3)):
            spec={"parameters":["x"],"responses":["value"],"deterministic":True,
                  "command":[sys.executable,"model.py",str(factor)],"inputs":{"model.py":str(model)},
                  "identity":{"solver_revision":"relocated-linear-v1","configuration_id":role,
                              "data_id":role,"environment_id":"installed-smoke","seed":1}}
            write(role+".json",spec)
            experiments.append({"name":role,"role":role,"spec":role+".json",
                                "observed":[1.4*factor],"sigma":[.1]})
        write("problem.json",{"schema":1,"parameters":[{"name":"x","lower":.5,"upper":2.,
              "initial":1.,"prior_mean":1.,"prior_sd":2.}],"experiments":experiments,
              "options":{"budget":40,"iterations":10,"fd_step":.0001,"gradient_tolerance":1e-7}})
        # Ignore PYTHONPATH and user-site imports; use the installed siblings.
        def invoke(script,*args):
            subprocess.run([sys.executable,"-E","-s",str(tools/script),*map(str,args)],cwd=work,check=True)
        invoke("inverse_problem.py","validate","problem.json")
        invoke("inverse_problem.py","run","problem.json","--root","run")
        report=json.loads((work/"run/inverse_report.json").read_text())
        expected=(400*1.4+.25)/(400+.25)
        gate(report["calibration"]["reason"]=="converged" and
             abs(report["calibration"]["parameters"][0]-expected)<1e-7 and
             math.isclose(report["posterior"]["covariance"][0][0],1/400.25,rel_tol=1e-9),
             "installed workbench numerical mismatch")
        gate(report["actual_solver_calls"]>0,"installed model was not executed")
        invoke("audit_inverse.py","problem.json","run","audit.json")
        audit=json.loads((work/"audit.json").read_text())
        gate(audit["data_rank"]==1 and audit["projected_gradient"]<1.01e-7,"installed independent audit")
        invoke("inverse_problem.py","run","problem.json","--root","run")
        resumed=json.loads((work/"run/inverse_report.json").read_text())
        gate(resumed["actual_solver_calls"]==0 and resumed["calibration"]==report["calibration"],
             "installed deterministic reuse failed")
        invoke("inverse_problem.py","view","run/inverse_report.json","view.html")
        gate("Recovered" in (work/"view.html").read_text(),"installed viewer missing")
        invoke("slurm_campaign.py","--help")
        invoke("slurm_rank_probe.py","--help")
        invoke("joint_periodic_view.py","--help")
        invoke("audit_joint_periodic.py","--help")
        invoke("inverse_task.py","--help")
        invoke("sensitivity_view.py","--help")
        invoke("inverse_task_view.py","--help")
        invoke("profile_likelihood.py","--help")
        invoke("profile_array.py","--help")
        invoke("profile_regions.py","--help")
        invoke("profile_refinement_array.py","--help")
        invoke("profile_report.py","--help")
        invoke("profile_batches.py","--help")
        invoke("gui_view.py","--help")
        invoke("gui_view.py","capabilities")
        invoke("gui_parameters.py","--help")
        invoke("gui_parameters.py","units")
        invoke("gui_parameter_editor.py","--help")
        invoke("gui_inverse_plan.py","--help")
        invoke("gui_workflow.py","--help")
        invoke("gui_model_map.py","--help")
        invoke("native_periodic_task.py","--help")
        invoke("native_periodic_sample.py","--help")
        invoke("archived_inverse_view.py","--help")
        invoke("gui_task.py","--help")
        invoke("slurm_study.py","--help")
        invoke("sensitivity_task.py","--help")
        # Exercise the relocated GUI-bound controller and workflow, not
        # only --help. Reuse the same manufactured model specification.
        sys.path.insert(0,str(tools))
        import gui_parameters as gp
        import gui_inverse_plan as planner
        import gui_view as gui
        import profile_contours
        gate(profile_contours.trace([])["paths"] == [], "missing profile contour support")
        gate(gui.provider('profile-sweep').SCHEMA == 'eonopt.profile-sweep.v1',
             'missing installed profile cutoff sweep')
        gate(gui.provider("sensitivity-workbench").SCHEMA == "eonopt.sensitivity-workbench.v1",
             "missing sensitivity workbench provider")
        import gui_workflow as workflow
        cfg={'schema':gp.CONFIG,'parameters':[{'name':'x','quantity':'dimensionless',
             'unit':'1','solver_unit':'1','lower':.5,'upper':2.,'initial':1.,
             'scale':'linear','prior_mean':1.,'prior_sd':2.}],
             'responses':[{'name':'value','quantity':'dimensionless','unit':'1','solver_unit':'1'}],
             'observations':[{'name':e['name'],'role':e['role'],'responses':[
                 {'name':'value','unit':'1','value':e['observed'][0],'sigma':e['sigma'][0]}]}
                 for e in experiments]}
        specs=[gp.read(work/e['spec']) for e in experiments]
        contract=gp.compile_config(cfg,specs)
        req={'schema':planner.REQUEST,'base_contract_sha256':contract['contract_sha256'],
             'bindings':[{'name':e['name'],'spec':e['spec'],
                          'spec_sha256':planner.sha((work/e['spec']).read_bytes())} for e in experiments],
             'options':{'budget':40,'iterations':10,'fd_step':.0001,'gradient_tolerance':1e-7},
             'max_model_callbacks':46}
        write('config.json',cfg)
        write('plan-request.json',req)
        plan=planner.from_files(work/'config.json',work/'plan-request.json')
        invoke('gui_inverse_plan.py','build','--config','config.json','--request','plan-request.json',
               '--problem','bound-problem.json')
        invoke('gui_inverse_plan.py','prepare','--config','config.json','--request','plan-request.json',
               '--problem','bound-problem.json','--root','job',
               '--expected-plan-sha256',plan['plan_sha256'],'--max-total-model-callbacks',46)
        invoke('inverse_task.py','run','--root','job')
        invoke('inverse_task.py','verify','--root','job')
        state=(work/'job/state.json').read_bytes()
        gate(json.loads(state)['stationary'],'relocated GUI inverse not stationary')
        invoke('inverse_task.py','run','--root','job')
        gate((work/'job/state.json').read_bytes()==state,'relocated task replay changed state')
        write('view-request.json',{'schema':gui.REQUEST,'kind':'inverse-task','evidence':{'root':'job'}})
        invoke('gui_view.py','build','--request','view-request.json','--view','gui-view.json')
        view=json.loads((work/'gui-view.json').read_bytes())
        gate(view['payload']['source']['plan_sha256']==plan['plan_sha256'],'installed plan binding missing')
        gate(view['payload']['completion']['execution_budget']['remaining_model_callbacks']==0,
             'installed cumulative budget mismatch')
        write('diagnostics.json',{'schema':gui.REQUEST,'kind':'inverse-workbench','evidence':{'root':'job'}})
        for action in ('build','verify'):
            invoke('gui_view.py',action,'--request','diagnostics.json','--view','diagnostics-view.json')
        diagnostics=json.loads((work/'diagnostics-view.json').read_bytes())['payload']
        gate(diagnostics['source']['view_sha256']==view['payload']['view_sha256'],
             'relocated inverse workbench source mismatch')
        write('design.json',{'schema':gui.REQUEST,'kind':'profile-design',
                             'evidence':{'root':'job','cutoff':4.,'max_model_callbacks':45}})
        invoke('gui_view.py','build','--request','design.json','--view','design-view.json')
        invoke('profile_design.py','--request','design.json','--view','design-view.json',
               '--output','profile-request.json')
        design=json.loads((work/'design-view.json').read_bytes())['payload']
        gate(design['source_view_sha256']==diagnostics['view_sha256'] and
             design['callback_upper_bound']==45 and
             json.loads((work/'profile-request.json').read_bytes())==design['request'],
             'relocated profile design mismatch')
        write('workflow-request.json',{'schema':workflow.REQUEST,'entries':[{
            'model_id':'manufactured','case_id':'inverse','kind':'inverse-task','request':'view-request.json',
            'expected_envelope_sha256':view['envelope_sha256']}]})
        invoke('gui_workflow.py','build','--request','workflow-request.json','--workflow','workflow.json')
        invoke('gui_workflow.py','verify','--request','workflow-request.json','--workflow','workflow.json')
        print("INSTALLED_WORKBENCH relocation, analytic inverse, independent audit, zero-call resume and bound workflow PASS")


if __name__=="__main__":
    main()
