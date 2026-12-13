#!/usr/bin/env python3
"""New refined two-domain FSI parameter inversion and MPI comparison.
Default is a modest CI fixture; increase resolution/ranks on a qualified cluster.
This is black-box calibration, not a global FSI adjoint benchmark.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from eonopt_run import run, write_json, read_json, file_digest
from fsi_inverse import freeze
from structured_tet import box_mesh

ENV=["PATH","HOME","USER","LOGNAME","TMPDIR","TMP","TEMP","LD_LIBRARY_PATH",
     "CONDA_PREFIX","PETSC_DIR","OPAL_PREFIX","PMIX_INSTALL_PREFIX","PRTE_PREFIX",
     "HWLOC_COMPONENTS","OMPI_MCA_pml","OMPI_MCA_btl","OMPI_MCA_rmaps_base_oversubscribe",
     "PRTE_MCA_rmaps_default_mapping_policy","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path);p.add_argument("executable",type=Path);p.add_argument("revision")
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--resolution",type=int,default=6)
    p.add_argument("--ranks",type=int,default=2)
    p.add_argument("--timeout",type=int,default=180)
    a=p.parse_args()
    n=a.resolution
    if not 2<=n<=60 or not 2<=a.ranks<=128 or a.timeout<=0:
        p.error("resolution 2..60, ranks 2..128 and positive timeout required")
    repo=a.repo.resolve();exe=a.executable.resolve(strict=True)
    mpi=(Path(os.environ["CONDA_PREFIX"])/"bin/mpiexec").resolve(strict=True)
    root=a.root.resolve();fixture=root/"fixture";fixture.mkdir(parents=True,exist_ok=True)
    fluid,fstats=box_mesh(n,n,n,0.,1.,1,10)
    solid,sstats=box_mesh(max(2,n//2),n,n,1.,1.25,11,20,1000000)
    freeze(fixture/"fluid.msh",fluid);freeze(fixture/"solid.msh",solid)
    case=json.loads((repo/"cases/fsi/domains/case.yaml").read_text())
    case["output"]="solution.vtu";case["fsi"].update(young=123.7,pressure=.84,dt=.02,steps=4)
    original=json.dumps(case,sort_keys=True,indent=2)
    freeze(fixture/"prepare.yaml",original)
    case["fsi"]["young"]="@EONOPT:E@"
    template=json.dumps(case,sort_keys=True,indent=2).replace('"@EONOPT:E@"','@EONOPT:E@')
    freeze(fixture/"template",template)
    part=fixture/"partition";prep=fixture/"partition_receipt.json"
    expected={"executable_sha256":file_digest(exe),"prepare_sha256":file_digest(fixture/"prepare.yaml"),
              "fluid_sha256":file_digest(fixture/"fluid.msh"),"solid_sha256":file_digest(fixture/"solid.msh"),"ranks":a.ranks}
    def partition_files():
        return {str(f.relative_to(fixture)):file_digest(f) for f in sorted(part.rglob("*")) if f.is_file()}
    if prep.exists():
        receipt=read_json(prep)
        if receipt["identity"]!=expected or receipt["files"]!=partition_files():
            raise RuntimeError("partition identity changed; use new experiment directory")
    else:
        if part.exists():raise RuntimeError("incomplete partition; preserve evidence and choose new directory")
        t=time.perf_counter()
        with (root/"prepare.log").open("w") as out:
            proc=subprocess.run([str(mpi),"-n","1",str(exe),"-case",str(fixture/"prepare.yaml"),"-prepare",str(part),"-parts",str(a.ranks)],stdout=out,stderr=subprocess.STDOUT,timeout=a.timeout)
        if proc.returncode:raise RuntimeError("partition failed; see "+str(root/"prepare.log"))
        files=partition_files()
        if not files:raise RuntimeError("no partition files")
        receipt={"identity":expected,"files":files,"elapsed_seconds":time.perf_counter()-t};write_json(prep,receipt)
    fields=["position","velocity","residual","endpoint_min_fluid_j","endpoint_min_solid_j"]
    names=[f"{f}_{k}" for k in range(1,5) for f in fields]
    adapter=Path(__file__).with_name("solver_adapter.py").resolve()
    rows=[]
    def solve(E,ranks):
        config={"kind":"sim","executable":str(exe),"template":"template","launcher":[str(mpi),"-n",str(ranks)],
                "fsi_trajectory":4,"metrics":fields,"extra_args":["-partition","partition"] if ranks>1 else []}
        ap=fixture/f"adapter-{ranks}.json";freeze(ap,json.dumps(config,sort_keys=True))
        inputs={"solver_adapter.py":str(adapter),"adapter.json":str(ap),"template":str(fixture/"template"),
                "fluid.msh":str(fixture/"fluid.msh"),"solid.msh":str(fixture/"solid.msh")}
        if ranks>1:inputs.update({rel:str(fixture/rel) for rel in receipt["files"]})
        spec={"parameters":["E"],"responses":names,"identity":{"solver_revision":a.revision,"configuration_id":f"refined-domains-n{n}-r{ranks}-v1",
              "data_id":"structured-matching-tet4","environment_id":"locked-petsc-3.23.7","seed":3},
              "identity_files":[str(exe),str(mpi)],"command":[sys.executable,"solver_adapter.py","adapter.json"],
              "inputs":inputs,"inherit_env":ENV,"deterministic":True,"timeout_seconds":a.timeout}
        try:rec=run(spec,[E],root/"runs")
        except Exception:
            logs=sorted((root/"runs").glob("*/attempt-*/*.log"),key=lambda f:f.stat().st_mtime)
            for log in logs[-3:]:
                print(f"--- {log} ---\n"+log.read_text(errors="replace")[-10000:],file=sys.stderr)
            raise
        vals=rec["responses"];pv=[]
        for k in range(4):
            pos,vel,res,fj,sj=vals[5*k:5*k+5]
            if not(0<=res<1e-6 and fj>0 and sj>0):raise RuntimeError("FSI convergence/mesh gate")
            pv.extend([pos,vel])
        rows.append({"E":E,"ranks":ranks,"trajectory":pv,"key":rec["key"],"cache_hit":rec["cache_hit"],
                     "elapsed_seconds":rec["finished"]-rec["started"]})
        write_json(root/"progress.json",rows)
        return pv
    truth=123.7
    reference=solve(truth,1);distributed=solve(truth,a.ranks)
    scales=[max(abs(x),1e-9) for x in reference]
    rank_error=max(abs(x-y)/s for x,y,s in zip(reference,distributed,scales))
    if rank_error>1e-4:raise RuntimeError("serial/MPI trajectory mismatch")
    # The reference is from the serial solver. Inverse uses only distributed
    # solves and final position; independent velocity is a held-out observable.
    target=reference[-2];left,right=95.,150.
    fl=solve(left,a.ranks)[-2]-target;fr=solve(right,a.ranks)[-2]-target
    if fl*fr>=0 or abs(fl-fr)<1e-10:raise RuntimeError("inverse bracket failed")
    best=(float("inf"),None,None)
    for _ in range(11):
        mid=.5*(left+right);y=solve(mid,a.ranks);f=y[-2]-target
        if abs(f)<best[0]:best=(abs(f),mid,y)
        if f==0:break
        if f*fl>0:left,fl=mid,f
        else:right,fr=mid,f
    err=abs(best[1]-truth)/truth
    held=abs(best[2][-1]-reference[-1])/scales[-1]
    report={"resolution":n,"fluid":fstats,"solid":sstats,
            "total_tetrahedra":fstats["tetrahedra"]+sstats["tetrahedra"],"ranks":a.ranks,
            "truth":truth,"recovered":best[1],"relative_parameter_error":err,"held_out_velocity_error":held,
            "serial_mpi_max_relative_trajectory_difference":rank_error,
            "partition_elapsed_seconds":receipt["elapsed_seconds"],
            "reference_wall_seconds":rows[0]["elapsed_seconds"],"distributed_wall_seconds":rows[1]["elapsed_seconds"],
            "model_calls":sum(not row["cache_hit"] for row in rows),"rows":rows}
    write_json(root/"inverse_report.json",report)
    print(json.dumps(report,indent=2))
    if err>.005 or held>.01:raise RuntimeError("refined FSI inverse tolerance failed")
if __name__=="__main__":main()
