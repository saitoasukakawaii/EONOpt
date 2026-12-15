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
from eonopt_run import canonical, digest, file_digest, read_json, write_json, run, numeric, request
from slurm_allocation import allocation_receipt


def material_identity(spec):
    # The campaign is tied to the staged files and explicitly declared solver
    # executables, not just the paths recorded in the specification.
    files = [Path(p).resolve(strict=True) for p in spec.get("inputs", {}).values()]
    files += [Path(p).resolve(strict=True) for p in spec.get("identity_files", [])]
    files += [Path(__file__).resolve(), Path(__file__).with_name("eonopt_run.py").resolve(), Path(__file__).with_name("slurm_allocation.py").resolve()]
    return {str(p): file_digest(p) for p in files}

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

def allocation_flags(spec, ranks, resources):
    """Explicit optional resource constraints, preserving old one-node manifests.

    For >1 nodes the application must use an srun step with exactly the
    declared task count. No inference from a solver command or local host.
    """
    if resources is None:
        return []
    if not isinstance(resources, dict) or set(resources) != {"nodes", "tasks_per_node", "memory_mb", "partition"}:
        raise ValueError("invalid resource profile")
    nodes, per, mem, partition = (resources[k] for k in ("nodes", "tasks_per_node", "memory_mb", "partition"))
    if type(nodes) is not int or not 1 <= nodes <= ranks or type(per) is not int or per < 1 or nodes*per != ranks:
        raise ValueError("explicit balanced rank allocation required: nodes*tasks_per_node=ranks")
    if mem is not None and (type(mem) is not int or mem < 1):
        raise ValueError("invalid per-node memory MiB")
    if partition is not None and (not isinstance(partition, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", partition)):
        raise ValueError("invalid Slurm partition")
    if nodes > 1:
        launcher = spec.get("launcher", [])
        if (not isinstance(launcher, list) or not launcher or
            Path(launcher[0]).name != "srun" or
            launcher[1:] != ["--nodes="+str(nodes), "--ntasks="+str(ranks),
                             "--ntasks-per-node="+str(per)]):
            raise ValueError("multi-node launcher must explicitly match balanced srun allocation")
    flags = ["--nodes="+str(nodes), "--ntasks-per-node="+str(per)]
    if mem is not None:
        flags.append("--mem="+str(mem)+"M")
    if partition is not None:
        flags.append("--partition="+partition)
    return flags


def initialize(root, spec, points, workers, ranks, walltime, resources=None, expected_keys=None):
    root = Path(root).resolve()
    if not isinstance(points, list) or not points or not spec.get("deterministic", False):
        raise ValueError("nonempty deterministic campaign required")
    if type(workers) is not int or type(ranks) is not int or min(workers, ranks) < 1 or not re.fullmatch(r"\d{1,3}:\d{2}:\d{2}", walltime):
        raise ValueError("invalid resource request")
    frozen = [numeric(p, len(spec["parameters"])) for p in points]
    if len({digest(canonical(p)) for p in frozen}) != len(frozen):
        raise ValueError("duplicate campaign points")
    if expected_keys is not None:
        if (not isinstance(expected_keys, list) or len(expected_keys) != len(frozen) or
                any(not isinstance(k, str) or not re.fullmatch(r"[0-9a-f]{64}", k)
                    for k in expected_keys) or len(set(expected_keys)) != len(expected_keys)):
            raise ValueError("invalid frozen request keys")
        invariant, _ = request(spec, frozen[0])
        for point, key in zip(frozen, expected_keys):
            req = dict(invariant, parameters=dict(zip(spec["parameters"], point)))
            if digest(canonical(req)) != key:
                raise ValueError("frozen request identity mismatch at initialization")
    flags = allocation_flags(spec, ranks, resources)
    material = material_identity(spec)
    root.mkdir(parents=True, exist_ok=False)
    (root / "rows").mkdir()
    write_json(root / "spec.json", spec)
    write_json(root / "points.json", frozen)
    manifest = {"schema": 1, "id": uuid.uuid4().hex, "count": len(frozen), "workers": workers, "ranks": ranks,
                "walltime": walltime, "material": material, "spec_sha256": file_digest(root / "spec.json"), "points_sha256": file_digest(root / "points.json"), "submissions": []}
    if expected_keys is not None:
        write_json(root / "expected_keys.json", expected_keys)
        manifest["expected_keys_sha256"] = file_digest(root / "expected_keys.json")
    if resources is not None:
        manifest["resources"] = resources
        manifest["allocation_flags"] = flags
    write_json(root / "manifest.json", manifest)
    return manifest

def load(root):
    m = read_json(root / "manifest.json")
    if m["schema"] != 1 or m["spec_sha256"] != file_digest(root / "spec.json") or m["points_sha256"] != file_digest(root / "points.json"):
        raise RuntimeError("campaign inputs changed")
    spec = read_json(root / "spec.json")
    if allocation_flags(spec, m["ranks"], m.get("resources")) != m.get("allocation_flags", []):
        raise RuntimeError("campaign resource profile changed")
    if m["material"] != material_identity(spec):
        raise RuntimeError("campaign material or controller changed; create a new campaign")
    points = read_json(root / "points.json")
    if "expected_keys_sha256" in m:
        keys = frozen_keys(root, m)
        if len(keys) != len(points):
            raise RuntimeError("frozen request key count mismatch")
    return m, spec, points

def frozen_keys(root, manifest):
    if "expected_keys_sha256" not in manifest:
        return None
    path = root / "expected_keys.json"
    if file_digest(path) != manifest["expected_keys_sha256"]:
        raise RuntimeError("frozen request keys changed")
    keys = read_json(path)
    if (not isinstance(keys, list) or len(keys) != manifest["count"] or
            any(not isinstance(k, str) or not re.fullmatch(r"[0-9a-f]{64}", k) for k in keys) or
            len(set(keys)) != len(keys)):
        raise RuntimeError("invalid frozen request keys")
    return keys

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

def row_success(root, index, manifest, spec, points):
    path = root / "rows" / f"{index}.json"
    if not path.exists():
        return False
    row = read_json(path)
    if row.get("status") != "success":
        return False
    receipt = row["receipt"]
    keys = frozen_keys(root, manifest)
    if keys is not None and (receipt.get("key") != keys[index] or receipt.get("status") != "success"):
        raise RuntimeError("receipt does not match frozen request identity")
    if not re.fullmatch(r"[0-9a-f]{64}", receipt["key"]) or not re.fullmatch(r"attempt-[0-9a-f]{32}", receipt["attempt"]):
        raise RuntimeError("invalid campaign receipt path")
    req = root / "runs" / receipt["key"] / receipt["attempt"] / "request.json"
    raw = req.with_name("responses.json")
    request = read_json(req)
    if request["parameters"] != dict(zip(spec["parameters"], points[index])) or request["responses"] != spec["responses"] or request["identity"] != spec["identity"] or request["deterministic"] is not True:
        raise RuntimeError("campaign response does not belong to the declared experiment")
    if row["index"] != index or row["campaign"] != manifest["id"] or row["point"] != points[index] or row["spec_sha256"] != manifest["spec_sha256"] or not raw.is_file() or file_digest(raw) != receipt["response_sha256"] or digest(canonical(request)) != receipt["key"] or numeric(read_json(raw)["responses"], len(receipt["responses"])) != receipt["responses"]:
        raise RuntimeError("invalid campaign success receipt")
    return True

def status(root, query=subprocess.check_output):
    m, spec, points = load(root)
    latest = {}
    uncertain = False
    for submission in m["submissions"]:
        if submission["state"] != "submitted":
            uncertain = True
            continue
        job = submission["job_id"]
        command = ["sacct", "-n", "-P", "-j", job, "--format=JobID%100,State,ExitCode"]
        if submission.get("cluster"):
            command += ["-M", submission["cluster"]]
        text = query(command, text=True)
        states = parse_sacct(text, job)
        for index in submission["indices"]:
            latest[index] = states.get(index, "UNKNOWN")
    rows = []
    for index in range(len(points)):
        if row_success(root, index, m, spec, points):
            state = "VERIFIED"
        elif (root / "rows" / str(index) / "controller.lock").exists():
            state = "LOCKED"
        else:
            state = latest.get(index, "UNSUBMITTED")
        rows.append({"index": index, "state": state})
    return {"uncertain_submission": uncertain, "rows": rows}

def validate_retry(retry, retry_states):
    if retry_states is not None:
        if (not retry or not isinstance(retry_states, (list, tuple, set, frozenset)) or
                not retry_states or any(not isinstance(s, str) or s not in TERMINAL for s in retry_states)):
            raise ValueError("explicit retry states must be known terminal states")


def submission_indices(m, current, retry, retry_states):
    validate_retry(retry, retry_states)
    if current["uncertain_submission"]:
        raise RuntimeError("submission outcome uncertain; reconcile scheduler manually, never blindly resubmit")
    if not retry and m["submissions"]:
        raise RuntimeError("campaign already submitted; use retry")
    if retry_states is None:
        indices = [row["index"] for row in current["rows"] if row["state"] == "UNSUBMITTED" or (retry and row["state"] in TERMINAL)]
    else:
        indices = [row["index"] for row in current["rows"] if row["state"] in retry_states]
    return indices


def submit(root, retry=False, query=subprocess.check_output, execute=subprocess.check_output,
           retry_states=None, before_intent=None):
    validate_retry(retry, retry_states)
    root = Path(root).resolve()
    with exclusive(root):
        m, spec, points = load(root)
        current = status(root, query)
        indices = submission_indices(m, current, retry, retry_states)
        if before_intent is not None:
            before_intent(m, current, tuple(indices))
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
                "--time=" + m["walltime"]] + allocation_flags(spec, m["ranks"], m.get("resources")) + [str(script)]
        output = execute(args, text=True).strip()
        if not re.fullmatch(r"\d+(;[A-Za-z0-9_.-]+)?", output):
            raise RuntimeError("ambiguous sbatch response; reconcile submission intent")
        fields = output.split(";")
        entry.update(state="submitted", job_id=fields[0], cluster=fields[1] if len(fields)>1 else None)
        write_json(root / "manifest.json", m)
        return {"submitted": True, "job_id": entry["job_id"], "indices": indices}

def reconcile(root, intent, job_id, query=subprocess.check_output):
    root = Path(root).resolve()
    if not re.fullmatch(r"\d+", job_id):
        raise ValueError("invalid scheduler job ID")
    with exclusive(root):
        m, _, _ = load(root)
        entries = [x for x in m["submissions"] if x["id"] == intent and x["state"] == "intent"]
        if len(entries) != 1:
            raise RuntimeError("unknown or already resolved submission intent")
        entry = entries[0]
        output = query(["sacct", "-n", "-P", "-j", job_id, "--format=JobID%100,JobName%100,State"], text=True)
        found = set()
        for line in output.splitlines():
            fields = line.split("|")
            match = re.fullmatch(re.escape(job_id) + r"_(\d+)", fields[0]) if fields else None
            if match and len(fields) >= 3 and fields[1].strip() == "eonopt-" + intent:
                found.add(int(match[1]))
        if found != set(entry["indices"]):
            raise RuntimeError("scheduler array identity incomplete or mismatched")
        entry.update(state="submitted", job_id=job_id, cluster=None, reconciled=True)
        write_json(root / "manifest.json", m)
        return entry

def worker(root, index):
    root = Path(root).resolve()
    m, spec, points = load(root)
    if not 0 <= index < len(points):
        raise ValueError("campaign row out of bounds")
    row = {"index": index, "campaign": m["id"], "point": points[index], "spec_sha256": m["spec_sha256"], "time": time.time()}
    # Per-row exclusion prevents a duplicate worker from overwriting a success
    # receipt with a racing failure. Stale row locks require operator inspection.
    row_dir = root / "rows" / str(index)
    row_dir.mkdir(exist_ok=True)
    with exclusive(row_dir):
        if row_success(root, index, m, spec, points):
            row = read_json(root / "rows" / f"{index}.json")
            current, _ = request(spec, points[index])
            if digest(canonical(current)) != row["receipt"]["key"]:
                raise RuntimeError("worker runtime identity changed; create a new campaign")
            return row
        try:
            allocation = allocation_receipt(m.get("resources"), m["ranks"], spec.get("threads",1), index, os.environ)
            if allocation is not None:
                row["allocation"] = allocation
            keys = frozen_keys(root, m)
            if keys is not None and digest(canonical(request(spec, points[index])[0])) != keys[index]:
                raise RuntimeError("worker runtime differs from frozen request")
            receipt = run(spec, points[index], root / "runs")
            if keys is not None and (receipt.get("key") != keys[index] or
                    digest(canonical(request(spec, points[index])[0])) != keys[index]):
                raise RuntimeError("worker runtime or receipt differs from frozen request")
        except Exception as e:
            write_json(root / "rows" / f"{index}.json", {**row, "status": "failed", "error": str(e)})
            raise
        row.update(status="success", receipt=receipt)
        write_json(root / "rows" / f"{index}.json", row)
        return row

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["init", "submit", "status", "retry", "worker", "reconcile"])
    p.add_argument("root", type=Path)
    p.add_argument("--spec", type=Path)
    p.add_argument("--points", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--walltime", default="01:00:00")
    p.add_argument("--nodes", type=int)
    p.add_argument("--tasks-per-node", type=int)
    p.add_argument("--memory-mb", type=int)
    p.add_argument("--partition")
    p.add_argument("--index", type=int)
    p.add_argument("--intent")
    p.add_argument("--job-id")
    a = p.parse_args()
    if a.mode == "init":
        if not a.spec or not a.points:
            p.error("init requires spec and points")
        resources = None
        if any(v is not None for v in (a.nodes,a.tasks_per_node,a.memory_mb,a.partition)):
            if a.nodes is None or a.tasks_per_node is None:
                p.error("explicit --nodes and --tasks-per-node required with resource profile")
            resources = {"nodes":a.nodes,"tasks_per_node":a.tasks_per_node,
                         "memory_mb":a.memory_mb,"partition":a.partition}
        result = initialize(a.root, read_json(a.spec), read_json(a.points), a.workers, a.ranks, a.walltime, resources)
    elif a.mode == "worker":
        if a.index is None:
            p.error("worker requires index")
        result = worker(a.root, a.index)
    elif a.mode == "reconcile":
        if not a.intent or not a.job_id:
            p.error("reconcile requires intent and job ID")
        result = reconcile(a.root, a.intent, a.job_id)
    elif a.mode == "status":
        result = status(a.root)
    else:
        result = submit(a.root, a.mode == "retry")
    print(json.dumps(result, allow_nan=False))

if __name__ == "__main__":
    main()
