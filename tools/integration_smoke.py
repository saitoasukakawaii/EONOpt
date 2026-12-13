#!/usr/bin/env python3
"""Test actual EON solver executables using new parameter values, not accepted benchmarks."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from eonopt_run import run, read_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=["cardio","mesh","sim"])
    p.add_argument("solver_repo",type=Path)
    p.add_argument("executable",type=Path)
    p.add_argument("revision")
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    repo=a.solver_repo.resolve()
    exe=a.executable.resolve(strict=True)
    script=Path(__file__).with_name("solver_adapter.py").resolve()
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        adapter={"kind":a.kind,"executable":str(exe),"template":"template"}
        inputs={"solver_adapter.py":str(script),"adapter.json":str(d/"adapter.json")}
        if a.kind=="cardio":
            adapter.update(mapping={"R":["modules",7,"R"]},metrics=[["CO_L_min"],["P_AO_mean_mmHg"]])
            params=["R"]; point=[.9]; responses=["CO","P_AO"]
            inputs["template"]=str(repo/"examples/mixed_r.json")
            cfg=read_json(inputs["template"])
            if cfg["modules"][7]["name"]!="bed":
                raise RuntimeError("pinned Cardio0D template changed")
        elif a.kind=="mesh":
            adapter.update(mapping={"radius":["geometry","stations",1,"radius"]},metrics=[["mean_ratio","min"],["tetrahedra"]])
            params=["radius"];point=[3.1];responses=["quality","cells"]
            inputs["template"]=str(repo/"examples/tube-cfd.json")
        else:
            src=(repo/"cases/poisson/case.yaml").read_text()
            src=src.replace("diffusivity: 2.0","diffusivity: @EONOPT:k@").replace("output: ../../results/poisson/solution.vtu","output: solution.vtu")
            (d/"template").write_text(src)
            inputs["template"]=str(d/"template")
            inputs["cube.msh"]=str(repo/"cases/poisson/cube.msh")
            adapter.update(metrics=["l2_error","true_residual"])
            params=["k"];point=[2.3];responses=["l2_error","residual"]
        (d/"adapter.json").write_text(json.dumps(adapter))
        spec={"parameters":params,"responses":responses,
              "identity":{"solver_revision":a.revision,"configuration_id":"integration-smoke-v1","data_id":"pinned-template","environment_id":"explicit-CI-build","seed":1},
              "identity_files":[str(exe)],"command":[sys.executable,"solver_adapter.py","adapter.json"],"inputs":inputs,"deterministic":False}
        receipt=run(spec,point,a.root)
        x,y=receipt["responses"]
        if a.kind=="cardio" and not (0<x<30 and 0<y<300):
            raise RuntimeError("Cardio0D smoke sanity check failed")
        if a.kind=="mesh" and not (0<x<=1 and y>0):
            raise RuntimeError("EONMesh smoke sanity check failed")
        if a.kind=="sim" and not (x>=0 and 0<=y<1e-6):
            raise RuntimeError("EONSim smoke residual check failed")
        print(json.dumps(receipt,indent=2))

if __name__=="__main__":
    main()
