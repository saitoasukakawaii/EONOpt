#!/usr/bin/env python3
"""Versioned bounded inverse problem, local full-trajectory FD and Gaussian UQ.

Trusted local JSON only: solver specs may execute programs. No server or GUI
accepts executable commands. A calibration uses the existing receipt cache.
"""
import argparse
import html
import json
import math
from pathlib import Path
import sys
from calibration import calibrate, solve, dot
from eonopt_run import read_json, write_json, run, numeric, file_digest, request, canonical, digest
from slurm_campaign import exclusive, initialize


def check(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def positive(x):
    return finite(x) and x > 0


def load_problem(path):
    path = Path(path).resolve(strict=True)
    # Hash precisely the same bytes that are parsed, not a second read.
    raw = path.read_bytes()
    p = json.loads(raw.decode('utf-8'))
    check(isinstance(p, dict) and set(p) == {"schema", "parameters", "experiments", "options"}
          and p["schema"] == 1, "unsupported inverse schema")
    parameters = p["parameters"]
    check(isinstance(parameters, list) and 0 < len(parameters) <= 32, "invalid parameter count")
    names, lower, upper, initial, mean, sd = [], [], [], [], [], []
    for x in parameters:
        check(isinstance(x, dict) and set(x) == {"name", "lower", "upper", "initial", "prior_mean", "prior_sd"},
              "invalid parameter fields")
        name = x["name"]
        check(isinstance(name, str) and name and name not in names, "duplicate parameter name")
        l, u, v, m, s = (x[k] for k in ("lower", "upper", "initial", "prior_mean", "prior_sd"))
        check(all(finite(a) for a in (l, u, v, m)) and l < u and math.isfinite(u-l)
              and l <= v <= u and l <= m <= u and positive(s), "invalid parameter bound or prior")
        names.append(name); lower.append(l); upper.append(u); initial.append(v); mean.append(m); sd.append(s)
    opts = p["options"]
    check(isinstance(opts, dict) and set(opts) == {"budget", "iterations", "fd_step", "gradient_tolerance"},
          "invalid inverse options")
    check(type(opts["budget"]) is int and 1 <= opts["budget"] <= 100000
          and type(opts["iterations"]) is int and 1 <= opts["iterations"] <= 1000
          and positive(opts["fd_step"]) and opts["fd_step"] < .1
          and positive(opts["gradient_tolerance"]) and opts["gradient_tolerance"] < 1, "invalid inverse limits")
    experiments = p["experiments"]
    check(isinstance(experiments, list) and 2 <= len(experiments) <= 64, "invalid experiment count")
    loaded, seen, ids = [], set(), set()
    for e in experiments:
        check(isinstance(e, dict) and set(e) == {"name", "role", "spec", "observed", "sigma"}, "invalid experiment fields")
        name = e["name"]
        check(isinstance(name, str) and name and name not in seen and e["role"] in ("train", "holdout"), "invalid experiment identity")
        seen.add(name)
        spec_path = (path.parent / e["spec"]).resolve(strict=True)
        check(spec_path not in ids, "same model spec reused across train/holdout")
        ids.add(spec_path)
        spec_raw = spec_path.read_bytes()
        spec = json.loads(spec_raw.decode('utf-8'))
        check(spec["parameters"] == names and spec.get("deterministic") is True, "parameter order or deterministic contract mismatch")
        check(isinstance(spec["responses"], list) and len(spec["responses"]) > 0, "empty response layout")
        observed = numeric(e["observed"], len(spec["responses"]))
        sigma = numeric(e["sigma"], len(observed))
        check(all(positive(s) for s in sigma), "invalid observation standard deviation")
        # Different filenames alone are not an independent experiment.
        identity = spec["identity"]["configuration_id"], spec["identity"]["data_id"]
        check(all(z["identity"] != identity for z in loaded), "duplicate experiment identity")
        loaded.append({"name": name, "role": e["role"], "spec": spec, "spec_path": str(spec_path),
                       "spec_sha256": digest(spec_raw), "identity": identity, "observed": observed, "sigma": sigma})
    check({e["role"] for e in loaded} == {"train", "holdout"}, "training and held-out experiments required")
    return {"path": str(path), "sha256": digest(raw), "names": names, "lower": lower, "upper": upper,
            "initial": initial, "mean": mean, "sd": sd, "options": opts, "experiments": loaded}


def posterior(columns, prior_sd):
    """Physical-coordinate local Gauss-Newton inverse precision, no noise refit."""
    n = len(prior_sd)
    check(n > 0 and len(columns) == n and all(positive(s) for s in prior_sd), "posterior dimension/prior")
    m = len(columns[0])
    check(m and all(len(c) == m and all(finite(v) for v in c) for c in columns), "invalid sensitivity")
    H = [[dot(a, b) + (1/prior_sd[i]**2 if i == j else 0.)
          for j, b in enumerate(columns)] for i, a in enumerate(columns)]
    C = [[0.]*n for _ in range(n)]
    for j in range(n):
        col = solve(H, [float(i == j) for i in range(n)])
        for i in range(n):
            C[i][j] = col[i]
    inverse_error = max(abs(dot(H[i], [C[k][j] for k in range(n)]) - float(i == j))
                        for i in range(n) for j in range(n))
    check(inverse_error < 1e-7 and all(C[i][i] > 0 for i in range(n)), "posterior inverse audit")
    symmetry = max(abs(C[i][j]-C[j][i])/max(1e-300, abs(C[i][j]), abs(C[j][i]),
                    math.sqrt(C[i][i])*math.sqrt(C[j][j])) for i in range(n) for j in range(n))
    check(symmetry < 1e-7, "posterior symmetry audit")
    return {"precision": H, "covariance": C, "standard_deviation": [math.sqrt(C[i][i]) for i in range(n)],
            "inverse_error": inverse_error, "symmetry_error": symmetry,
            "scope": "local unconstrained Gaussian approximation; not a truncated or nonlinear posterior"}


def execute(problem, root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root):
        return _execute(problem, root)


def _execute(problem, root):
    manifest_path = root / "problem_identity.json"
    def static_request(e, x):
        req, _ = request(e["spec"], list(x))
        payload = dict(req);payload.pop("parameters")
        return req, digest(canonical(payload))
    frozen = {e["name"]: static_request(e, problem["initial"])[1] for e in problem["experiments"]}
    identity = {"problem_sha256": problem["sha256"], "specs": {
        e["name"]: e["spec_sha256"] for e in problem["experiments"]}, "runtime_material": frozen}
    if manifest_path.exists():
        check(read_json(manifest_path) == identity, "inverse configuration changed; create new run root")
    else:
        write_json(manifest_path, identity)
    records = []
    training = [e for e in problem["experiments"] if e["role"] == "train"]
    holdout = [e for e in problem["experiments"] if e["role"] == "holdout"]
    def evaluate(x, experiments, purpose):
        output = []
        for e in experiments:
            req, key = static_request(e, x)
            check(key == frozen[e["name"]], "solver material changed during calibration")
            rec = run(e["spec"], list(x), root / "evaluations")
            check(rec["key"] == digest(canonical(req)), "evaluation identity changed during staging")
            predicted = numeric(rec["responses"], len(e["observed"]))
            weighted = [(a-b)/s for a,b,s in zip(predicted,e["observed"],e["sigma"])]
            check(all(finite(v) for v in weighted), "nonfinite weighted residual")
            output.extend(weighted)
            records.append({"purpose": purpose, "experiment": e["name"], "parameters": list(x),
                            "key": rec["key"], "cache_hit": bool(rec.get("cache_hit", False)),
                            "objective": .5*dot(weighted, weighted)})
            write_json(root / "progress.json", records)
        return output
    def residual(x):
        return evaluate(x, training, "optimization") + [(v-m)/s for v,m,s in zip(x,problem["mean"],problem["sd"])]
    x0 = problem["initial"]
    initial_data = evaluate(x0, training, "initial_audit")
    initial_holdout = evaluate(x0, holdout, "initial_holdout")
    o = problem["options"]
    result = calibrate(residual, x0, problem["lower"], problem["upper"], budget=o["budget"],
                       step=o["fd_step"], tolerance=o["gradient_tolerance"], max_iterations=o["iterations"], min_unit_step=0.)
    x = result["parameters"]
    final_data = evaluate(x, training, "final_audit")
    final_holdout = evaluate(x, holdout, "final_holdout")
    # Distinct audit calls outside the optimizer's declared residual budget.
    columns = []
    for j, (l,u) in enumerate(zip(problem["lower"],problem["upper"])):
        a,b = list(x),list(x)
        h = o["fd_step"]*(u-l)
        a[j],b[j] = max(l,x[j]-h),min(u,x[j]+h)
        ya,yb = evaluate(a,training,"sensitivity_minus"),evaluate(b,training,"sensitivity_plus")
        check(b[j] > a[j], "unrepresentable FD step")
        columns.append([(v-w)/(b[j]-a[j]) for w,v in zip(ya,yb)])
    covariance = posterior(columns, problem["sd"])
    # Verify the report has not silently redefined any experiment.
    check(file_digest(problem["path"]) == problem["sha256"] and all(
        file_digest(e["spec_path"]) == e["spec_sha256"] for e in problem["experiments"]), "configuration changed during inverse")
    result = {"schema": 1, "names": problem["names"], "initial": x0, "calibration": result,
              "data_objective_initial": .5*dot(initial_data,initial_data), "data_objective_final": .5*dot(final_data,final_data),
              "holdout_initial": .5*dot(initial_holdout,initial_holdout), "holdout_final": .5*dot(final_holdout,final_holdout),
              "physical_weighted_sensitivity_columns": columns, "posterior": covariance,
              "evaluation_receipts": records, "actual_solver_calls": sum(not r["cache_hit"] for r in records),
              "identity": identity, "sensitivity_method": "full forward trajectory finite differences; not a coupled adjoint"}
    write_json(root / "inverse_report.json", result)
    return result


def render_report(report, output):
    """Static, self-contained, read-only local workbench. No script or commands."""
    esc = lambda x: html.escape(str(x), quote=True)
    c = report["calibration"]
    rows = "".join("<tr><td>"+esc(n)+"</td><td>"+esc(a)+"</td><td>"+esc(b)+"</td><td>"+esc(s)+"</td></tr>"
                   for n,a,b,s in zip(report["names"],report["initial"],c["parameters"],report["posterior"]["standard_deviation"]))
    metrics = "".join("<tr><th>"+esc(k)+"</th><td>"+esc(report[k])+"</td></tr>"
                      for k in ("data_objective_initial","data_objective_final","holdout_initial","holdout_final","actual_solver_calls"))
    trace = "".join("<tr><td>"+esc(t["iteration"])+"</td><td>"+esc(t["objective"])+"</td></tr>" for t in c["trace"])
    document = ("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
                "<title>EONOpt inverse report</title><style>body{font:16px system-ui;max-width:960px;margin:32px auto;padding:0 20px;color:#172b3a}"
                "table{border-collapse:collapse;width:100%;margin-bottom:24px}td,th{text-align:left;border-bottom:1px solid #ccd6df;padding:10px}"
                "h1,h2{color:#153c56}</style><h1>EONOpt inverse results</h1><p>Termination: "+esc(c["reason"])+"</p>"
                "<h2>Parameters (declared physical coordinates)</h2><table><tr><th>Parameter</th><th>Initial</th><th>Recovered</th><th>Local SD</th></tr>"+rows+"</table>"
                "<h2>Training and hold-out</h2><table>"+metrics+"</table><h2>Accepted iterations</h2><table><tr><th>Iteration</th><th>Objective</th></tr>"+trace+"</table>"
                "<p>"+esc(report["posterior"]["scope"])+"</p><p>"+esc(report["sensitivity_method"])+"</p></html>")
    Path(output).write_text(document, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("validate", "run"):
        q = sub.add_parser(mode); q.add_argument("problem", type=Path)
        if mode == "run": q.add_argument("--root", type=Path, required=True)
    q = sub.add_parser("view");q.add_argument("report",type=Path);q.add_argument("html",type=Path)
    q = sub.add_parser("campaign-init", help="prepare a preplanned Slurm evaluation campaign, without submission")
    q.add_argument("problem",type=Path);q.add_argument("experiment");q.add_argument("points",type=Path)
    q.add_argument("--root",type=Path,required=True);q.add_argument("--workers",type=int,default=1)
    q.add_argument("--ranks",type=int,required=True);q.add_argument("--nodes",type=int,required=True)
    q.add_argument("--tasks-per-node",type=int,required=True);q.add_argument("--walltime",default="01:00:00")
    q.add_argument("--memory-mb",type=int);q.add_argument("--partition")
    a = p.parse_args()
    if a.mode == "view":
        render_report(read_json(a.report), a.html);return
    problem = load_problem(a.problem)
    if a.mode == "campaign-init":
        matches = [e for e in problem["experiments"] if e["name"] == a.experiment]
        check(len(matches) == 1, "unknown experiment")
        points = read_json(a.points)
        check(isinstance(points,list) and points, "nonempty campaign points required")
        for point in points:
            x=numeric(point,len(problem["names"]))
            check(all(l<=v<=u for l,v,u in zip(problem["lower"],x,problem["upper"])), "campaign point outside parameter bounds")
        resource={"nodes":a.nodes,"tasks_per_node":a.tasks_per_node,
                  "memory_mb":a.memory_mb,"partition":a.partition}
        manifest=initialize(a.root,matches[0]["spec"],points,a.workers,a.ranks,a.walltime,resource)
        print(json.dumps(manifest,allow_nan=False));return
    if a.mode == "validate":
        print(json.dumps({"parameters": problem["names"], "experiments": [e["name"] for e in problem["experiments"]]}));return
    report = execute(problem, a.root)
    render_report(report, a.root / "inverse_report.html")
    print(json.dumps({"calibration": report["calibration"], "holdout_final": report["holdout_final"]}, allow_nan=False))


if __name__ == "__main__":
    main()
