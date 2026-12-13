#!/usr/bin/env python3
"""Run the actual Dakota executable through EONOpt's value-only fork interface."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from eonopt_run import read_json, write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dakota",type=Path)
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    root=a.root.resolve();root.mkdir(parents=True,exist_ok=False)
    exe=a.dakota.resolve(strict=True)
    version=subprocess.check_output([str(exe),"-v"],text=True)
    print(version)
    model=root/"model.py"
    model.write_text('import json\nx=json.load(open("parameters.json"))["x"]\njson.dump({"responses":[(x-.3)**2+1]},open("responses.json","w"))\n')
    spec={"parameters":["x"],"responses":["y"],"identity":{"solver_revision":"quadratic-v1","configuration_id":"dakota-grid","data_id":"analytic","environment_id":"dakota-executable","seed":1},
          "command":[sys.executable,"model.py"],"inputs":{"model.py":str(model)},"deterministic":True}
    write_json(root/"spec.json",spec)
    driver=root/"driver.sh"
    command=[sys.executable,str(Path(__file__).with_name("dakota_driver.py").resolve()),str(root/"spec.json"),str(root/"runs")]
    driver.write_text("#!/bin/sh\nset -eu\nexec "+shlex.join(command)+' "$@"\n');driver.chmod(0o755)
    (root/"dakota.in").write_text("""environment
  tabular_data
    tabular_data_file = 'table.dat'
method
  multidim_parameter_study
    partitions = 4
model
  single
variables
  continuous_design = 1
    lower_bounds = 0.0
    upper_bounds = 1.0
    descriptors = 'x'
interface
  analysis_drivers = './driver.sh'
    fork
      parameters_file = 'params.in'
      results_file = 'results.out'
      file_tag
      file_save
responses
  response_functions = 1
    descriptors = 'y'
  no_gradients
  no_hessians
""")
    with (root/"dakota.log").open("w") as out:
        result=subprocess.run([str(exe),"-i","dakota.in"],cwd=root,stdout=out,stderr=subprocess.STDOUT)
    print((root/"dakota.log").read_text(errors="replace")[-18000:])
    result.check_returncode()
    rows=[line.split() for line in (root/"table.dat").read_text().splitlines() if line.strip()]
    if rows[0][-2:]!=["x","y"] or len(rows)!=6:
        raise RuntimeError("unexpected Dakota tabular output")
    actual=sorted((float(row[-2]),float(row[-1])) for row in rows[1:])
    receipts=list((root/"runs").glob("*/success.json"))
    if len(receipts)!=5 or any(read_json(x)["status"]!="success" for x in receipts):
        raise RuntimeError("Dakota did not execute five EONOpt evaluations")
    for i,(x,y) in enumerate(actual):
        if abs(x-i/4)>1e-12 or abs(y-((x-.3)**2+1))>1e-8:
            raise RuntimeError("Dakota grid or analytic response mismatch")
    write_json(root/"report.json",{"version":version,"points":actual,"evaluations":len(receipts)})
    print("Actual Dakota fork grid PASS")

if __name__=="__main__":
    main()
