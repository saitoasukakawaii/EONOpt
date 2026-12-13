#!/usr/bin/env python3
"""Actual pinned native three-domain calibration; all targets are synthetic."""
import argparse
import json
import math
import os
from pathlib import Path
from eonopt_run import run, write_json
from inverse_problem import execute, load_problem, render_report

PINS = {
    "EONCardioCoupling": "0a01e1a7c8cad56e9360a4c028d95939e3bd432e",
    "EONCardio0D": "01d285332ca03dda19558f3aeb7b230e3ce13f57",
    "EONCardio1D": "2515d1f1d9487499c12ac8f14ae8bebbd9868ba6",
    "EONSim-new": "04eaf9c7c67f3779a50cffded95d22808c7bb5ac",
}
ENV = ["PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "TMP", "LD_LIBRARY_PATH",
       "CONDA_PREFIX", "PETSC_DIR", "OPAL_PREFIX", "PMIX_INSTALL_PREFIX",
       "PRTE_PREFIX", "HWLOC_COMPONENTS", "OMPI_MCA_pml", "OMPI_MCA_btl",
       "OMPI_MCA_rmaps_base_oversubscribe", "PRTE_MCA_rmaps_default_mapping_policy",
       "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    p.add_argument("executable", type=Path)
    p.add_argument("mpiexec", type=Path)
    p.add_argument("coupling", type=Path)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve();root.mkdir(parents=True, exist_ok=False)
    case = a.case.resolve(strict=True)
    exe, mpi = a.executable.resolve(strict=True), a.mpiexec.resolve(strict=True)
    coupling = a.coupling.resolve(strict=True)
    patches = [coupling / "patches" / name for name in
               ("cardio1d-state-2515d1f1.patch", "eonsim-external-window-04eaf9c7.patch")]
    channels = ["p_A_pa", "p_interface_pa", "p_V_pa", "one_A_in_m3", "one_B_in_m3",
                "fsi_1_in_m3", "fsi_7_in_m3", "one_storage_m3", "fsi_storage_m3"]
    names = ["R0D", "E1D", "E3D"]
    truth = [1.08, 1.10, 1.12]
    experiments = []
    for role, head in (("train", .30), ("holdout", .34)):
        spec = {"parameters": names, "responses": [f"window{k}_{s}" for k in range(1,5) for s in channels],
                "identity": {"solver_revision": PINS, "configuration_id": "native-ring-four-windows-"+role,
                             "data_id": "synthetic-head-"+str(head), "environment_id": "locked-petsc-3.23.7", "seed": 1},
                "command": [str(exe), "case.yaml", "work", "parameters.json", str(head)],
                "launcher": [str(mpi), "-n", "2"],
                "identity_files": [str(exe), str(mpi)] + [str(x.resolve(strict=True)) for x in patches],
                "inputs": {"case.yaml": str(case), "fluid.msh": str(case.parent/"fluid.msh"),
                           "solid.msh": str(case.parent/"solid.msh")},
                "inherit_env": ENV, "deterministic": True, "timeout_seconds": 300}
        spec_path = root / (role+".json")
        write_json(spec_path, spec)
        receipt = run(spec, truth, root/"synthetic-targets")
        target = receipt["responses"]
        if len(target) != 36:
            raise RuntimeError("unexpected target shape")
        # Frozen synthetic measurement scales, per observable type and
        # scenario. No claim of calibrated physiological measurement noise.
        scales = [max(max(abs(target[i]) for i in range(j,36,9)), 1e-4 if j<3 else 1e-10)
                  for j in range(9)]
        sigma = [.005*scales[j%9] for j in range(36)]
        experiments.append({"name": role, "role": role, "spec": spec_path.name, "observed": target, "sigma": sigma})
    config = {"schema":1, "parameters": [{"name":n,"lower":.7,"upper":1.4,"initial":1.,"prior_mean":1.,"prior_sd":10.}
                                        for n in names], "experiments":experiments,
              "options":{"budget":65,"iterations":8,"fd_step":.001,"gradient_tolerance":1e-6}}
    path = root/"problem.json";write_json(path,config)
    report = execute(load_problem(path),root/"inverse")
    render_report(report,root/"inverse"/"inverse_report.html")
    x = report["calibration"]["parameters"]
    maximum_error = max(abs(v/t-1) for v,t in zip(x,truth))
    result = {"truth":truth, "recovered":x, "max_relative_parameter_error":maximum_error,
              "initial":report["data_objective_initial"], "final":report["data_objective_final"],
              "holdout_initial":report["holdout_initial"], "holdout_final":report["holdout_final"],
              "posterior":report["posterior"], "optimizer_stop":report["calibration"]["reason"],
              "actual_solver_calls":report["actual_solver_calls"],
              "scope":"native three-domain synthetic ring, full-trajectory FD; no native coupled adjoint"}
    write_json(root/"acceptance.json",result)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not (0 <= result["final"] < .1*result["initial"] and
            0 <= result["holdout_final"] < result["holdout_initial"] and maximum_error < .05 and
            result["posterior"]["inverse_error"] < 1e-7):
        raise RuntimeError("native three-domain inverse acceptance failed")


if __name__ == "__main__":
    main()
