#!/usr/bin/env python3
"""Dakota standard value-only fork driver: spec cache parameters-file results-file."""
import sys
from pathlib import Path
from eonopt_run import read_json, run


def parse(path, spec):
    lines = [s.split() for s in Path(path).read_text().splitlines() if s.strip()]
    n, tag = lines[0]
    n = int(n)
    if tag != "variables" or n != len(spec["parameters"]):
        raise ValueError("unexpected Dakota variables")
    values = {name: float(value) for value, name in lines[1:n+1]}
    if set(values) != set(spec["parameters"]):
        raise ValueError("Dakota variable names do not match")
    m, tag = lines[n+1]
    m = int(m)
    if tag != "functions" or m != len(spec["responses"]) or len(lines) < n+2+m:
        raise ValueError("unexpected Dakota functions")
    for i, (value, name) in enumerate(lines[n+2:n+2+m]):
        if value != "1" or name != "ASV_" + str(i+1) + ":" + spec["responses"][i]:
            raise ValueError("only matching value-only ASV is supported")
    return [values[name] for name in spec["parameters"]]


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: dakota_driver.py SPEC CACHE PARAMETERS RESULTS")
    spec, root, params, results = sys.argv[1:]
    out = Path(results)
    try:
        s = read_json(spec)
        r = run(s, parse(params, s), root)
        out.write_text("".join(f"{v:.17g} {name}\n" for v, name in zip(r["responses"], s["responses"])))
    except Exception as exc:
        out.write_text("FAIL\n")
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
