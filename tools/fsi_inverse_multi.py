#!/usr/bin/env python3
"""Actual EONSim FSI two-parameter synthetic inverse with held-out time steps."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from eonopt_run import run, write_json
from fsi_inverse import freeze
from calibration import calibrate, information_2d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path);p.add_argument("executable",type=Path);p.add_argument("revision")
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    root=a.root.resolve();fixture=root/"fixture";fixture.mkdir(parents=True,exist_ok=True)
    repo=a.repo.resolve();exe=a.executable.resolve(strict=True)
    mpi=(Path(os.environ["CONDA_PREFIX"])/"bin/mpiexec").resolve(strict=True)
    template=(repo/"cases/fsi/elastic.yaml").read_text()
    for old,new in [("young: 100","young: @EONOPT:E@"),("steps: 10","steps: 6"),("pressure: 1","pressure: @EONOPT:P@"),("output: ../../results/fsi/elastic.vtu","output: solution.vtu")]:
        if template.count(old)!=1:raise RuntimeError("pinned template changed: "+old)
        template=template.replace(old,new)
    freeze(fixture/"template",template)
    names=["position","velocity","residual","endpoint_min_fluid_j","endpoint_min_solid_j"]
    adapter={"kind":"sim","executable":str(exe),"template":"template","launcher":[str(mpi),"-n","1"],"fsi_trajectory":6,"metrics":names}
    freeze(fixture/"adapter.json",json.dumps(adapter,sort_keys=True))
    spec={"parameters":["E","P"],"responses":[f"{name}_{k}" for k in range(1,7) for name in names],
          "identity":{"solver_revision":a.revision,"configuration_id":"elastic-two-parameter-v1","data_id":"pinned-fsi-cube","environment_id":"locked-petsc-3.23.7","seed":2},
          "identity_files":[str(exe),str(mpi)],"command":[sys.executable,"solver_adapter.py","adapter.json"],
          "inputs":{"solver_adapter.py":str(Path(__file__).with_name("solver_adapter.py").resolve()),"adapter.json":str(fixture/"adapter.json"),"template":str(fixture/"template"),"cube.msh":str(repo/"cases/fsi/cube.msh")},
          "inherit_env":["PATH","HOME","USER","LOGNAME","TMPDIR","TMP","TEMP","LD_LIBRARY_PATH","CONDA_PREFIX","PETSC_DIR","OPAL_PREFIX","PMIX_INSTALL_PREFIX","PRTE_PREFIX","HWLOC_COMPONENTS","OMPI_MCA_pml","OMPI_MCA_btl","OMPI_MCA_rmaps_base_oversubscribe","PRTE_MCA_rmaps_default_mapping_policy","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"],"deterministic":True,"timeout_seconds":180}
    rows=[]
    def solve(x):
        rec=run(spec,x,root/"runs")
        response=rec["responses"];out=[]
        for k in range(6):
            pos,vel,res,fj,sj=response[5*k:5*k+5]
            if not(0<=res<1e-6 and fj>0 and sj>0):raise RuntimeError("FSI convergence/mesh gate failed")
            out.extend([pos,vel])
        rows.append({"parameters":x,"responses":out,"key":rec["key"],"cache_hit":rec["cache_hit"]})
        write_json(root/"progress.json",rows)
        return out
    truth=[118.7,.93];low=[75.,.65];high=[160.,1.25]
    target=solve(truth)
    train=[0,1,4,5,10,11]  # steps 1,3,6
    test=[2,3,6,7,8,9]    # steps 2,4,5
    # Deterministic bounded synthetic perturbations, 0.02% relative to each measured component.
    noise=[.0002,-.0001,.00015,-.0002,.0001,-.00015]
    observations=[target[i]*(1+e) for i,e in zip(train,noise)]
    scales=[max(abs(target[i]),1e-9) for i in train]
    def residual(x):
        y=solve(x)
        return [(y[i]-v)/s for i,v,s in zip(train,observations,scales)]
    result=calibrate(residual,[90.,1.1],low,high,budget=85,tolerance=1e-7,max_iterations=15)
    x=result["parameters"];prediction=solve(x)
    error=[abs(v-t)/abs(t) for v,t in zip(x,truth)]
    held=max(abs(prediction[i]-target[i])/max(abs(target[i]),1e-9) for i in test)
    columns=[]
    for j in range(2):
        left,right=x[:],x[:];delta=1e-4*(high[j]-low[j]);left[j]-=delta;right[j]+=delta
        a,b=residual(left),residual(right)
        columns.append([(v-u)/2e-4 for u,v in zip(a,b)])
    info=information_2d(columns)
    report={"truth":truth,"recovered":x,"relative_parameter_error":error,"held_out_max_relative_error":held,"fisher":info,
            "noise_relative":noise,"training_indices":train,"held_out_indices":test,"calibration":result,"evaluations":len(rows),"model_calls":sum(not r["cache_hit"] for r in rows)}
    write_json(root/"inverse_report.json",report)
    print(json.dumps(report,indent=2))
    if max(error)>.02 or held>.01 or info["rank"]!=2 or result["objective"]>1e-5:
        raise RuntimeError("two-parameter FSI recovery did not meet predeclared tolerances")
if __name__=="__main__":main()
