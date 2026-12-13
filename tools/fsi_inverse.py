#!/usr/bin/env python3
"""New synthetic elastic FSI inverse problem on the pinned actual EONSim executable."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from eonopt_run import run, write_json

def freeze(path, content):
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise RuntimeError("existing inverse fixture differs: " + str(path))
    else:
        path.write_text(content, encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path)
    p.add_argument("executable",type=Path)
    p.add_argument("revision")
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    root=a.root.resolve(); fixture=root/"fixture";fixture.mkdir(parents=True,exist_ok=True)
    repo=a.repo.resolve();exe=a.executable.resolve(strict=True)
    prefix=os.environ.get("CONDA_PREFIX")
    if not prefix:
        raise RuntimeError("activate the pinned EONSim PETSc environment")
    mpi=(Path(prefix)/"bin/mpiexec").resolve(strict=True)
    original=(repo/"cases/fsi/elastic.yaml").read_text()
    # New material/load/time-step configuration; do not reuse a verified old case.
    for old,new in [("young: 100","young: @EONOPT:E@"),("steps: 10","steps: 4"),
                    ("pressure: 1","pressure: 0.87"),("output: ../../results/fsi/elastic.vtu","output: solution.vtu")]:
        if original.count(old)!=1:raise RuntimeError("pinned FSI fixture changed: "+old)
        original=original.replace(old,new)
    freeze(fixture/"template",original)
    adapter={"kind":"sim","executable":str(exe),"template":"template",
             "launcher":[str(mpi),"-n","1"],"fsi_step":4,
             "metrics":["position","velocity","residual","endpoint_min_fluid_j","endpoint_min_solid_j"]}
    freeze(fixture/"adapter.json",json.dumps(adapter,sort_keys=True))
    script=Path(__file__).with_name("solver_adapter.py").resolve()
    spec={"parameters":["E"],"responses":adapter["metrics"],
          "identity":{"solver_revision":a.revision,"configuration_id":"synthetic-elastic-inverse-v1","data_id":"pinned-fsi-cube","environment_id":"locked-petsc-3.23.7","seed":1},
          "identity_files":[str(exe),str(mpi)],"command":[sys.executable,"solver_adapter.py","adapter.json"],
          "inputs":{"solver_adapter.py":str(script),"adapter.json":str(fixture/"adapter.json"),"template":str(fixture/"template"),"cube.msh":str(repo/"cases/fsi/cube.msh")},
          "inherit_env":["PATH","HOME","USER","LOGNAME","TMPDIR","TMP","TEMP","LD_LIBRARY_PATH","CONDA_PREFIX","PETSC_DIR","OPAL_PREFIX","PMIX_INSTALL_PREFIX","PRTE_PREFIX","HWLOC_COMPONENTS","OMPI_MCA_pml","OMPI_MCA_btl","OMPI_MCA_rmaps_base_oversubscribe","PRTE_MCA_rmaps_default_mapping_policy","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"],
          "deterministic":True,"timeout_seconds":180}
    rows=[]
    def solve(E):
        receipt=run(spec,[E],root/"runs")
        position,velocity,residual,fj,sj=receipt["responses"]
        if not (0<=residual<1e-6 and fj>0 and sj>0):
            raise RuntimeError("FSI nonlinear residual or element quality failed")
        rows.append({"E":E,"position":position,"velocity":velocity,"residual":residual,"key":receipt["key"],"cache_hit":receipt["cache_hit"]})
        write_json(root/"progress.json",rows)
        return position,velocity
    true_E=112.3
    target,target_v=solve(true_E)
    left,right=80.,140.
    f_left=solve(left)[0]-target;f_right=solve(right)[0]-target
    if not f_left*f_right<0 or abs(f_left-f_right)<1e-10:
        raise RuntimeError("FSI observable does not bracket target with detectable sensitivity")
    # Monotone scalar inverse within a tested bracket. No use of the true E
    # in the iteration. An independent velocity observable is held out.
    best=(float("inf"),None,None)
    for _ in range(11):
        mid=.5*(left+right);position,velocity=solve(mid);error=position-target
        if abs(error)<best[0]:best=(abs(error),mid,velocity)
        if error==0:break
        if f_left*error>0:left,f_left=mid,error
        else:right,f_right=mid,error
    err=abs(best[1]-true_E)/true_E
    vel_error=abs(best[2]-target_v)/max(abs(target_v),1e-12)
    report={"synthetic_true_E":true_E,"recovered_E":best[1],"relative_parameter_error":err,
            "absolute_position_error":best[0],"held_out_velocity_relative_error":vel_error,
            "evaluations":len(rows),"model_calls":sum(not x["cache_hit"] for x in rows),"rows":rows}
    write_json(root/"inverse_report.json",report)
    print(json.dumps(report,indent=2))
    if err>0.003 or vel_error>0.01 or best[0]>max(1e-10,abs(target)*.003):
        raise RuntimeError("FSI synthetic parameter recovery tolerance not met")

if __name__=="__main__":
    main()
