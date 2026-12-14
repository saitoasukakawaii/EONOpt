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
        invoke("gui_view.py","--help")
        invoke("gui_view.py","capabilities")
        invoke("gui_parameters.py","--help")
        invoke("gui_parameters.py","units")
        invoke("gui_parameter_editor.py","--help")
        invoke("gui_inverse_plan.py","--help")
        invoke("gui_workflow.py","--help")
        invoke("gui_model_map.py","--help")
        print("INSTALLED_WORKBENCH relocation, analytic inverse, independent audit, zero-call resume PASS")


if __name__=="__main__":
    main()
