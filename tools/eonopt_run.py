#!/usr/bin/env python3
"""Persistent external solver evaluation. Python 3.10+, standard library only."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("xb") as f:
        f.write(canonical(obj) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    # Directory metadata durability where supported.
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def relative(name):
    p = Path(name)
    if not p.parts or p.is_absolute() or ".." in p.parts or str(p) == ".":
        raise ValueError("unsafe relative path: " + str(name))
    return p


def numeric(values, count):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError("unexpected response dimension")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError("nonfinite or nonnumeric response")
    return [float(x) for x in values]


def request(spec, point):
    names = spec["parameters"]
    if not names or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("invalid parameter names")
    point = numeric(point, len(names))
    identity = spec["identity"]
    for k in ("solver_revision", "configuration_id", "data_id", "environment_id", "seed"):
        if k not in identity or identity[k] in (None, ""):
            raise ValueError("missing identity: " + k)
    responses = spec["responses"]
    if not isinstance(responses, list) or not responses or len(set(responses)) != len(responses):
        raise ValueError("invalid responses")
    if not isinstance(spec.get("deterministic", False), bool):
        raise ValueError("deterministic must be boolean")
    command = spec["command"]
    if not isinstance(command, list) or not command or not all(isinstance(a, str) for a in command):
        raise ValueError("command must be an argument list")
    launcher = spec.get("launcher", [])
    if not isinstance(launcher, list) or not all(isinstance(a, str) for a in launcher):
        raise ValueError("launcher must be an argument list")
    inherit = spec.get("inherit_env", ["PATH", "SYSTEMROOT", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"])
    overrides = spec.get("environment", {})
    if not isinstance(inherit, list) or any(not isinstance(k, str) or not k or "=" in k or "\0" in k for k in inherit):
        raise ValueError("inherit_env must be a list of environment variable names")
    if not isinstance(overrides, dict) or any(not isinstance(k, str) or not k or "=" in k or "\0" in k or not isinstance(v, str) or "\0" in v for k, v in overrides.items()):
        raise ValueError("environment must map names to strings")
    env = {k: os.environ[k] for k in inherit if k in os.environ}
    env.update(overrides)
    threads = spec.get("threads", 1)
    if type(threads) is not int or threads < 1:
        raise ValueError("invalid thread count")
    env["OMP_NUM_THREADS"] = str(threads)
    # Hash environment rather than persisting its values; never store credentials.
    env_hash = digest(canonical(env))
    programs = {}
    for args in (command, launcher):
        if args:
            exe = shutil.which(args[0], path=env.get("PATH"))
            if exe is None:
                raise FileNotFoundError(args[0])
            programs[args[0]] = {"path": str(Path(exe).resolve()), "sha256": file_digest(exe)}
    identities = {}
    for name in spec.get("identity_files", []):
        path = str(Path(name).resolve(strict=True))
        identities[path] = file_digest(path)
    inputs = {}
    reserved = {"parameters.json", "responses.json", "stdout.log", "stderr.log", "receipt.json", "request.json"}
    for dest, src in spec.get("inputs", {}).items():
        dest = str(relative(dest))
        if Path(dest).parts[0] in reserved or dest in inputs:
            raise ValueError("reserved or duplicate input destination")
        src = Path(src).resolve(strict=True)
        if not src.is_file():
            raise ValueError("inputs must be files")
        inputs[dest] = {"source": str(src), "sha256": file_digest(src)}
    timeout = spec.get("timeout_seconds", 3600)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("invalid timeout")
    req = {"schema": 1, "identity": identity, "parameters": dict(zip(names, point)), "responses": responses,
           "command": command, "launcher": launcher, "programs": programs, "environment_sha256": env_hash,
           "inputs": inputs, "identity_files": identities, "timeout_seconds": timeout, "deterministic": spec.get("deterministic", False)}
    return req, env


def run(spec, point, root):
    req, env = request(spec, point)
    if not req["deterministic"]:
        req["attempt_nonce"] = uuid.uuid4().hex
    key = digest(canonical(req))
    base = Path(root).resolve() / key
    base.mkdir(parents=True, exist_ok=True)
    lock = base / "lock"
    # Atomic per-key exclusion. Do not steal stale locks; inspect the running job first.
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError("evaluation locked: " + key) from None
    try:
        write_json(lock / "owner.json", {"pid": os.getpid(), "time": time.time()})
        success = base / "success.json"
        if req["deterministic"] and success.exists():
            r = read_json(success)
            attempt = base / relative(r["attempt"])
            raw = attempt / "responses.json"
            if r["key"] != key or r["status"] != "success" or not raw.is_file() or file_digest(raw) != r["response_sha256"] or read_json(attempt / "request.json") != req:
                raise RuntimeError("cache integrity check failed: " + key)
            out = numeric(read_json(raw)["responses"], len(req["responses"]))
            if out != r["responses"]:
                raise RuntimeError("cache receipt mismatch")
            return {**r, "cache_hit": True}
        attempt = base / ("attempt-" + uuid.uuid4().hex)
        attempt.mkdir()
        write_json(attempt / "request.json", req)
        write_json(attempt / "parameters.json", req["parameters"])
        receipt = {"schema": 1, "key": key, "attempt": attempt.name, "started": time.time(), "status": "failed"}
        try:
            for dest, item in req["inputs"].items():
                p = attempt / dest
                p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item["source"], p)
                if file_digest(p) != item["sha256"]:
                    raise RuntimeError("input changed during staging: " + dest)
            for item in req["programs"].values():
                if file_digest(item["path"]) != item["sha256"]:
                    raise RuntimeError("executable changed during staging")
            for path, expected in req["identity_files"].items():
                if file_digest(path) != expected:
                    raise RuntimeError("identity file changed: " + path)
            command = list(req["command"])
            command[0] = req["programs"][command[0]]["path"]
            launcher = list(req["launcher"])
            if launcher:
                launcher[0] = req["programs"][launcher[0]]["path"]
            with (attempt / "stdout.log").open("wb") as out, (attempt / "stderr.log").open("wb") as err:
                process = subprocess.Popen(launcher + command, cwd=attempt, env=env, stdout=out, stderr=err,
                                           start_new_session=(os.name == "posix"))
                try:
                    process.wait(timeout=req["timeout_seconds"])
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        process.kill()
                    process.wait()
                    raise
            receipt["returncode"] = process.returncode
            if process.returncode != 0:
                raise RuntimeError(f"solver failed: {process.returncode}; see {attempt / 'stderr.log'}")
            raw = attempt / "responses.json"
            if raw.is_symlink() or not raw.is_file():
                raise RuntimeError("missing ordinary response file")
            values = numeric(read_json(raw)["responses"], len(req["responses"]))
            receipt.update(status="success", responses=values, response_sha256=file_digest(raw))
        except Exception as exc:
            receipt["error"] = str(exc)
            raise
        finally:
            receipt["finished"] = time.time()
            write_json(attempt / "receipt.json", receipt)
        if req["deterministic"]:
            write_json(success, receipt)
        return {**receipt, "cache_hit": False}
    finally:
        shutil.rmtree(lock)


def batch(spec, points, root, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    # Preserve row order. Deduplicate identical requests inside a single batch.
    unique = {}
    keys = []
    for point in points:
        req, _ = request(spec, point)
        k = digest(canonical(req))
        if not req["deterministic"]:
            k += ":" + str(len(keys))
        keys.append(k)
        unique.setdefault(k, point)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {k: pool.submit(run, spec, p, root) for k, p in unique.items()}
        return [jobs[k].result() for k in keys]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "batch", "worker", "slurm"])
    parser.add_argument("spec", type=Path)
    parser.add_argument("points", type=Path, help="JSON point or array of points")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--index", type=int)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--walltime", default="01:00:00")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    spec, points = read_json(args.spec), read_json(args.points)
    if args.mode == "run":
        result = run(spec, points, args.root)
    elif args.mode == "batch":
        result = batch(spec, points, args.root, args.workers)
    elif args.mode == "worker":
        if args.index is None or not 0 <= args.index < len(points):
            raise ValueError("worker index out of range")
        result = run(spec, points[args.index], args.root)
    else:
        if not points or args.ranks < 1 or args.workers < 1 or not spec.get("deterministic", False):
            raise ValueError("invalid Slurm resource request; deterministic spec required")
        # No shell-generated argument interpolation. Wrap via POSIX shlex quoting.
        import shlex
        args.root.mkdir(parents=True, exist_ok=True)
        frozen = args.root.resolve() / ("slurm-" + uuid.uuid4().hex)
        frozen.mkdir()
        write_json(frozen / "spec.json", spec)
        write_json(frozen / "points.json", points)
        if len({digest(canonical(request(spec, p)[0])) for p in points}) != len(points):
            raise ValueError("duplicate points in Slurm array; deduplicate first")
        cmd = [sys.executable, str(Path(__file__).resolve()), "worker", str(frozen / "spec.json"), str(frozen / "points.json"), "--root", str(args.root.resolve())]
        script = "#!/bin/sh\nset -eu\nexec " + shlex.join(cmd) + ' --index "$SLURM_ARRAY_TASK_ID"\n'
        args.root.mkdir(parents=True, exist_ok=True)
        path = args.root.resolve() / ("slurm-" + uuid.uuid4().hex + ".sh")
        path.write_text(script, encoding="utf-8")
        command = ["sbatch", "--parsable", "--array=0-" + str(len(points)-1) + "%" + str(args.workers),
                   "--ntasks=" + str(args.ranks), "--cpus-per-task=" + str(spec.get("threads", 1)), "--time=" + args.walltime, str(path)]
        result = {"command": command, "script": str(path)}
        if args.submit:
            result["job_id"] = subprocess.check_output(command, text=True).strip()
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
