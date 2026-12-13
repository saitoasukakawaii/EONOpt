#!/usr/bin/env python3
"""Real Slurm job array failure/retry test (not a mock, not production deployment)."""
import argparse
import json
from pathlib import Path
import sys
import time
from eonopt_run import read_json,write_json
from slurm_campaign import initialize,submit,status

def wait(root,want,seconds=240):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        result=status(root)
        states=[r["state"] for r in result["rows"]]
        print(states,flush=True)
        if states==want:return result
        time.sleep(3)
    raise RuntimeError("real scheduler did not reach declared states: "+str(states))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);a=p.parse_args()
    root=a.root.resolve();root.mkdir(parents=True,exist_ok=False)
    model=root/"model.py"
    model.write_text("""import json
from pathlib import Path
x=json.load(open("parameters.json"))["x"]
# Inject a one-time process failure for row 1. Successful response is always
# the same deterministic x*x; the fault injection is not a model input change.
if x==2 and len(list(Path.cwd().parent.glob("attempt-*")))==1:
    raise RuntimeError("deliberate first-attempt failure")
json.dump({"responses":[x*x]},open("responses.json","w"))
""")
    spec={"parameters":["x"],"responses":["y"],"identity":{"solver_revision":"analytic-fault-fixture-v1","configuration_id":"actual-slurm-array","data_id":"analytic","environment_id":"single-node-ci","seed":1},"command":[sys.executable,"model.py"],"inputs":{"model.py":str(model)},"deterministic":True}
    camp=root/"campaign"
    initialize(camp,spec,[[1],[2],[3]],2,1,"00:05:00")
    first=submit(camp)
    if first["indices"]!=[0,1,2]:raise RuntimeError("initial array differs")
    wait(camp,["VERIFIED","FAILED","VERIFIED"])
    preserved=[read_json(camp/"rows"/f"{i}.json") for i in [0,2]]
    second=submit(camp,True)
    if second["indices"]!=[1]:raise RuntimeError("retry was not confined to failed row")
    wait(camp,["VERIFIED"]*3)
    if preserved!=[read_json(camp/"rows"/f"{i}.json") for i in [0,2]]:raise RuntimeError("successful rows were rerun")
    rows=[read_json(camp/"rows"/f"{i}.json") for i in range(3)]
    if [r["receipt"]["responses"] for r in rows]!=[[1.],[4.],[9.]]:raise RuntimeError("incorrect model response")
    if submit(camp,True)["submitted"]:raise RuntimeError("completed campaign resubmitted")
    write_json(root/"report.json",{"first":first,"retry":second,"states":["VERIFIED"]*3,"responses":[r["receipt"]["responses"] for r in rows]})
    print("Real Slurm failure/retry and successful-row reuse PASS")
if __name__=="__main__":main()
