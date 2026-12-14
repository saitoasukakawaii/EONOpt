#!/usr/bin/env python3
"""EON CLI adapter. Run in an isolated EONOpt attempt directory."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def at(document, path):
    for key in path:
        document = document[key]
    return document


def patch_json(document, params, mapping):
    if set(params) != set(mapping):
        raise ValueError("parameter mapping does not match")
    for name, path in mapping.items():
        if not path:
            raise ValueError("empty parameter path")
        target = at(document, path[:-1])
        old = target[path[-1]]
        val = params[name]
        if type(old) not in (int, float) or type(val) not in (int, float) or not math.isfinite(val):
            raise ValueError("non-numeric JSON parameter")
        target[path[-1]] = val
    return document


def patch_yaml(text, params):
    for name, value in params.items():
        token = "@EONOPT:" + name + "@"
        if text.count(token) != 1 or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("invalid or ambiguous YAML parameter token")
        text = text.replace(token, format(value, ".17g"))
    if "@EONOPT:" in text:
        raise ValueError("unresolved YAML parameter token")
    return text


def metrics_from_text(text, names):
    if "status=success" not in text.splitlines() or "status=failed" in text.splitlines():
        raise RuntimeError("EONSim success receipt absent")
    values = []
    for name in names:
        matches = re.findall(r"(?<![\w])" + re.escape(name) + r"=([^\s]+)", text)
        if len(matches) != 1:
            raise ValueError("missing or ambiguous EONSim metric: " + name)
        values.append(float(matches[0]))
    return values


def fsi_rows(text, step):
    if type(step) is not int or step < 1:
        raise ValueError("invalid FSI step")
    if "status=success" not in text.splitlines() or "status=failed" in text.splitlines():
        raise RuntimeError("EONSim success receipt absent")
    rows = []
    for line in text.splitlines():
        match = re.match(r"^fsi_step=(\d+)\s", line)
        if match:
            rows.append((int(match[1]), line))
    if [k for k, _ in rows] != list(range(1, step + 1)):
        raise RuntimeError("FSI accepted step sequence differs from declared experiment")
    return [line for _, line in rows]


def metrics_from_fsi_step(text, names, step):
    rows = fsi_rows(text, step)
    return metrics_from_text(rows[-1] + "\nstatus=success\n", names)


def metrics_from_fsi_trajectory(text, names, step):
    return [value for line in fsi_rows(text, step)
            for value in metrics_from_text(line + "\nstatus=success\n", names)]


def evaluate(spec, params):
    kind, exe = spec["kind"], spec["executable"]
    if kind not in ("cardio", "mesh", "sim") or not isinstance(exe, str):
        raise ValueError("invalid adapter")
    if kind in ("cardio", "mesh"):
        doc = patch_json(load(spec["template"]), params, spec["mapping"])
        Path("case.json").write_text(json.dumps(doc, allow_nan=False), encoding="utf-8")
        if kind == "cardio":
            subprocess.run([exe, "case.json", "--out", "solver_output"], check=True)
            report = load("solver_output/case.json")
            if report.get("converged") is not True:
                raise RuntimeError("Cardio0D did not converge")
        else:
            subprocess.run([exe, "build", "case.json", "-o", "solver_output"], check=True)
            subprocess.run([exe, "check", "solver_output"], check=True)
            report = load("solver_output/quality.json")
        values = [at(report, p) for p in spec["metrics"]]
    else:
        text = patch_yaml(Path(spec["template"]).read_text(encoding="utf-8"), params)
        Path("case.yaml").write_text(text, encoding="utf-8")
        args = spec.get("launcher", []) + [exe, "-case", "case.yaml", "-output", "solution.vtu"] + spec.get("extra_args", [])
        with Path("solver_stdout.log").open("w", encoding="utf-8") as f:
            subprocess.run(args, stdout=f, check=True)
        output = Path("solver_stdout.log").read_text()
        if "fsi_trajectory" in spec:
            values = metrics_from_fsi_trajectory(output, spec["metrics"], spec["fsi_trajectory"])
        elif "fsi_step" in spec:
            values = metrics_from_fsi_step(output, spec["metrics"], spec["fsi_step"])
        else:
            values = metrics_from_text(output, spec["metrics"])
    if not values or any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
        raise ValueError("nonfinite or nonnumeric metric")
    Path("responses.json").write_text(json.dumps({"responses": values}, allow_nan=False), encoding="utf-8")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    args = parser.parse_args()
    evaluate(load(args.spec), load("parameters.json"))


if __name__ == "__main__":
    main()
