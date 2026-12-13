#!/usr/bin/env python3
"""Persistent Slurm array controller. No automatic lock stealing or blind resubmit."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import uuid
from eonopt_run import canonical, digest, file_digest, read_json, write_json, run, numeric

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}

@contextmanager
def exclusive(path):
    lock = path / "controller.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError("campaign controller locked; inspect owner before manual recovery") from None
    try:
        write_json(lock / "owner.json", {"pid": os.getpid(), "time": time.time()})
        yield
    finally:
        (lock / "owner.json").unlink(missing_ok=True)
        lock.rmdir()

def initialize(root, spec, points, workers, ranks, walltime):
    root = Path(root).resolve()
    if not isinstance(points, list) or not points or not spec.get("deterministic", False):
        raise ValueError("nonempty deterministic campaign required")
    if type(workers) is not int or type(ranks) is not int or min(workers, ranks) < 1 or not re.fullmatch(r"\d{1,3}:\d{2}:\d{2}", walltime):
        raise ValueError("invalid resource request")
    frozen = [numeric(p, len(spec["parameters"])) for p in points]
    if len({digest(canonical(p)) for p in frozen}) != len(frozen):
        raise ValueError("duplicate campaign points")
    root.mkdir(parents=True, exist_ok=False)
    (root / "rows").mkdir()
    write_json(root / "spec.json", spec)
    write_json(root / "points.json", frozen)
    manifest = {"schema": 1, "id": uuid.uuid4().hex, "count": len(frozen), "workers": workers, "ranks": ranks,
                "walltime": walltime, "spec_sha256": file_digest(root / "spec.json"), "points_sha256": file_digest(root / "points.json"), "submissions": []}
    write_json(root / "manifest.json", manifest)
    return manifest

def load(root):
    m = read_json(root / "manifest.json")
    if m["schema"] != 1 or m["spec_sha256"] != file_digest(root / "spec.json") or m["points_sha256"] != file_digest(root / "points.json"):
        raise RuntimeError("campaign inputs changed")
    return m, read_json(root / "spec.json"), read_json(root / "points.json")

def parse_sacct(output, job):
    states = {}
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) < 3:
            continue
        match = re.fullmatch(re.escape(str(job)) + r"_(\d+)", fields[0])
        if not match:
            continue
        state = fields[1].strip().split()[0].rstrip("+") if fields[1].strip() else "UNKNOWN"
        index = int(match[1])
        if index in states and states[index] != state:
            raise RuntimeError("ambiguous scheduler state for row")
        states[index] = state
    return states

def row_success(root, index):
    path = root / "rows" / f"{index}.json"
    if not path.exists():
        return False
    row = read_json(path)
    if row.get("status") != "success":
        return False
    receipt = row["receipt"]
    req = root / "runs" / receipt["key"] / receipt["attempt"] / "request.json"
    raw = req.with_name("responses.json")
    request = read_json(req)
    m, _, points = load(root)
    if row["index"] != index or row["campaign"] != m["id"] or row["point"] != points[index] or row["spec_sha256"] != m["spec_sha256"] or not raw.is_file() or file_digest(raw) != receipt["response_sha256"] or digest(canonical(request)) != receipt["key"] or numeric(read_json(raw)["responses"], len(receipt["responses"])) != receipt["responses"]:
        raise RuntimeError("invalid campaign success receipt")
    return True

def status(root, query=subprocess.check_output):
    m, _, points = load(root)
    latest = {}
    uncertain = False
    for submission in m["submissions"]:
        if submission["state"] != "submitted":
            uncertain = True
            continue
        job = submission["job_id"]
        text = query(["sacct", "-n", "-P", "-j", job, "--format=JobIDRaw,State,ExitCode"], text=True)
        states = parse_sacct(text, job)
        for index in submission["indices"]:
            latest[index] = states.get(index, "UNKNOWN")
    rows = []
    for index in range(len(points)):
        if row_success(root, index):
            state = "VERIFIED"
        else:
            state = latest.get(index, "UNSUBMITTED")
        rows.append({"index": index, "state": state})
    return {"uncertain_submission": uncertain, "rows": rows}

def submit(root, retry=False, query=subprocess.check_output, execute=subprocess.check_output):
    root = Path(root).resolve()
    with exclusive(root):
        m, spec, points = load(root)
        current = status(root, query)
        if current["uncertain_submission"]:
            raise RuntimeError("submission outcome uncertain; reconcile scheduler manually, never blindly resubmit")
        if not retry and m["submissions"]:
            raise RuntimeError("campaign already submitted; use retry")
        indices = [row["index"] for row in current["rows"] if row["state"] == "UNSUBMITTED" or (retry and row["state"] in TERMINAL)]
        if not indices:
            return {"submitted": False, "status": current}
        # Unique submission intent is durable before sbatch. On ambiguous errors
        # leave the intent in place; operator must reconcile with Slurm.
        token = uuid.uuid4().hex[:12]
        entry = {"id": token, "state": "intent", "indices": indices, "time": time.time()}
        m["submissions"].append(entry)
        write_json(root / "manifest.json", m)
        script = root / f"submit-{token}.sh"
        cmd = [sys.executable, str(Path(__file__).resolve()), "worker", str(root)]
        script.write_text("#!/bin/sh\nset -eu\nexec " + shlex.join(cmd) + ' --index "$SLURM_ARRAY_TASK_ID"\n')
        args = ["sbatch", "--parsable", "--job-name=eonopt-" + token, "--array=" + ",".join(map(str, indices)) + "%" + str(m["workers"]),
                "--ntasks=" + str(m["ranks"]), "--cpus-per-task=" + str(spec.get("threads", 1)),
                "--time=" + m["walltime"], str(script)]
        output = execute(args, text=True).strip()
        if not re.fullmatch(r"\d+(;[A-Za-z0-9_.-]+)?", output):
            raise RuntimeError("ambiguous sbatch response; reconcile submission intent")
        entry.update(state="submitted", job_id=output.split(";")[0])
        write_json(root / "manifest.json", m)
        return {"submitted": True, "job_id": entry["job_id"], "indices": indices}

def worker(root, index):
    root = Path(root).resolve()
    m, spec, points = load(root)
    if not 0 <= index < len(points):
        raise ValueError("campaign row out of bounds")
    row = {"index": index, "campaign": m["id"], "point": points[index], "spec_sha256": m["spec_sha256"], "time": time.time()}
    if row_success(root, index):
        return read_json(root / "rows" / f"{index}.json")
    try:
        receipt = run(spec, points[index], root / "runs")
    except Exception as e:
        # Preserve a pre-existing successful row under a duplicate worker.
        if not row_success(root, index):
            write_json(root / "rows" / f"{index}.json", {**row, "status": "failed", "error": str(e)})
        raise
    row.update(status="success", receipt=receipt)
    write_json(root / "rows" / f"{index}.json", row)
    return row

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["init", "submit", "status", "retry", "worker"])
    p.add_argument("root", type=Path)
    p.add_argument("--spec", type=Path)
    p.add_argument("--points", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--walltime", default="01:00:00")
    p.add_argument("--index", type=int)
    a = p.parse_args()
    if a.mode == "init":
        if not a.spec or not a.points:
            p.error("init requires spec and points")
        result = initialize(a.root, read_json(a.spec), read_json(a.points), a.workers, a.ranks, a.walltime)
    elif a.mode == "worker":
        if a.index is None:
            p.error("worker requires index")
        result = worker(a.root, a.index)
    elif a.mode == "status":
        result = status(a.root)
    else:
        result = submit(a.root, a.mode == "retry")
    print(json.dumps(result, allow_nan=False))

if __name__ == "__main__":
    main()
