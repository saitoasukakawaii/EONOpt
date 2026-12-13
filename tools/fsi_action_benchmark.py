#!/usr/bin/env python3
"""Run the qualified action benchmark inside a current allocation (no sbatch).
The executable is the built eonopt_fsi_actions consumer. Results stay local.
Use fresh run directories and list every case dependency with --identity-file.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from eonopt_run import file_digest, write_json


def parse_evidence(text, ranks):
    rows = [line for line in text.splitlines() if line.startswith("FSI_ACTION_AUDIT ")]
    if len(rows) != 1 or not rows[0].endswith(" PASS"):
        raise RuntimeError("expected one qualified action audit receipt")
    raw = dict(re.findall(r"(\w+)=([^\s]+)", rows[0]))
    required = ("regenerated", "ranks", "cells", "steps", "gradient_relative", "replay_error",
                "recomputed", "peak_live_derivative_steps", "plan_entries", "plan_bytes",
                "forward_seconds", "reverse_seconds", "max_true_residual", "max_tolerance_ratio", "max_ksp_iterations")
    result = {}
    integers = {"regenerated", "ranks", "cells", "steps", "recomputed", "peak_live_derivative_steps",
                "plan_entries", "plan_bytes", "max_ksp_iterations"}
    for name in required:
        value = int(raw[name]) if name in integers else float(raw[name])
        if not math.isfinite(value) or value < 0:
            raise RuntimeError("invalid audit metric: "+name)
        result[name] = value
    if (result["ranks"] != ranks or result["regenerated"] != 1 or result["plan_entries"] != 0
            or result["steps"] != 6 or result["recomputed"] != 9 or result["peak_live_derivative_steps"] != 1
            or result["cells"] <= 0 or result["gradient_relative"] >= 3e-5
            or result["replay_error"] >= 1e-8 or result["max_tolerance_ratio"] > 5):
        raise RuntimeError("action audit outside declared verification scope")
    rss = [line for line in text.splitlines() if line.startswith("FSI_RSS ")]
    if len(rss) != 1:
        raise RuntimeError("missing or ambiguous per-rank RSS receipt")
    memory = dict(re.findall(r"(\w+)=([^\s]+)", rss[0]))
    if memory.get("source") != "getrusage_linux":
        raise RuntimeError("Linux rank RSS evidence required")
    maximum = int(memory["max_rank_peak_bytes"])
    total = int(memory["sum_rank_individual_peak_bytes"])
    if not 0 < maximum <= total <= ranks * maximum:
        raise RuntimeError("invalid rank RSS accounting")
    result.update(max_rank_peak_bytes=maximum, sum_rank_individual_peak_bytes=total)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("case", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--identity-file", action="append", type=Path, required=True)
    p.add_argument("--solver-revision", required=True)
    p.add_argument("--opt-revision", required=True)
    p.add_argument("--launcher", choices=["mpiexec", "srun"], default="mpiexec")
    p.add_argument("--srun-mpi")
    p.add_argument("--timeout", type=int, default=3600)
    a = p.parse_args()
    if not 1 <= a.ranks <= 1024 or not a.timeout > 0:
        p.error("invalid rank count or timeout")
    if a.srun_mpi and a.launcher != "srun":
        p.error("--srun-mpi requires srun")
    if a.launcher == "srun":
        if not os.environ.get("SLURM_JOB_ID"):
            p.error("srun requires an existing allocation; this script does not submit jobs")
        allocated = os.environ.get("SLURM_NTASKS")
        if allocated and int(allocated) < a.ranks:
            p.error("requested ranks exceed allocation")
    launch = shutil.which(a.launcher)
    if not launch:
        p.error("launcher not found in the qualified runtime")
    launch = str(Path(launch).resolve(strict=True))
    exe = a.executable.resolve(strict=True)
    case = a.case.resolve(strict=True)
    files = [exe, case, *[v.resolve(strict=True) for v in a.identity_file], Path(__file__).resolve(),
             Path(__file__).with_name("eonopt_run.py").resolve(), Path(launch)]
    identity = {str(v):file_digest(v) for v in files}
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cmd = [launch, "-n", str(a.ranks)] if a.launcher == "mpiexec" else [launch, "--ntasks="+str(a.ranks), "--cpus-per-task=1"]
    if a.srun_mpi:
        cmd += ["--mpi="+a.srun_mpi]
    cmd += [str(exe), str(case), str(root/"model"), "scaled", "regenerate"]
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    request = dict(schema=1, solver_revision=a.solver_revision,opt_revision=a.opt_revision,
                   files=identity, ranks=a.ranks, command=cmd, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                   thread_policy={k:env[k] for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")})
    write_json(root/"request.json", request)
    t = time.monotonic()
    try:
        with (root/"run.log").open("w") as out:
            proc = subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=a.timeout)
        proc.check_returncode()
        if any(file_digest(Path(path)) != digest for path,digest in identity.items()):
            raise RuntimeError("run dependency changed")
        result = parse_evidence((root/"run.log").read_text(errors="replace"), a.ranks)
        write_json(root/"receipt.json", dict(status="success", elapsed_seconds=time.monotonic()-t,
                   log_sha256=file_digest(root/"run.log"), metrics=result))
    except Exception as e:
        write_json(root/"receipt.json", dict(status="failed", elapsed_seconds=time.monotonic()-t, error=str(e)))
        raise


if __name__ == "__main__":
    main()
