#!/usr/bin/env python3
"""Check and summarize owned-field MPI measurements, without claiming speedup."""
import json
import math
from pathlib import Path
import sys

MARK = "FSI_OWNED_FIELD_BENCHMARK "
INTEGER_KEYS = ("ranks", "cells", "controls", "max_local_controls", "input_entry_bytes")
FLOAT_KEYS = ("max_setup_seconds", "max_solve_seconds", "final_velocity")


def report(log):
    rows = {}
    for line in log.splitlines():
        if MARK not in line:
            continue
        tail = line.split(MARK, 1)[1].strip()
        if not tail.endswith(" PASS"):
            raise ValueError("incomplete benchmark receipt")
        pairs = [item.split("=", 1) for item in tail[:-5].split()]
        fields = dict(pairs)
        if len(fields) != len(pairs) or set(fields) != set(INTEGER_KEYS + FLOAT_KEYS):
            raise ValueError("unexpected benchmark schema")
        row = {k: int(fields[k]) for k in INTEGER_KEYS}
        row.update({k: float(fields[k]) for k in FLOAT_KEYS})
        r = row["ranks"]
        if r in rows or r not in (1, 2, 4):
            raise ValueError("duplicate or unexpected rank count")
        if not all(math.isfinite(row[k]) for k in FLOAT_KEYS):
            raise ValueError("nonfinite benchmark receipt")
        if not (0 < row["max_local_controls"] <= row["controls"] <= row["cells"]
                and row["max_local_controls"] * r >= row["controls"]
                and row["input_entry_bytes"] > 0 and row["max_setup_seconds"] >= 0
                and row["max_solve_seconds"] > 0):
            raise ValueError("invalid material ownership or timing")
        rows[r] = row
    if set(rows) != {1, 2, 4}:
        raise ValueError("missing rank benchmark receipt")
    ref = rows[1]
    if ref["max_local_controls"] != ref["controls"]:
        raise ValueError("invalid serial material ownership")
    for row in rows.values():
        if (row["cells"], row["controls"]) != (ref["cells"], ref["controls"]):
            raise ValueError("mesh/control count differs across ranks")
        if row["input_entry_bytes"] * ref["controls"] != ref["input_entry_bytes"] * row["max_local_controls"]:
            raise ValueError("inconsistent material entry size")
        if not math.isclose(row["final_velocity"], ref["final_velocity"], rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("rank-dependent final velocity")
    return {
        "scope": "hosted-runner fixed-mesh primal timings; not production scaling",
        "measurements": [rows[r] for r in (1, 2, 4)],
        "velocity_absolute_tolerance": 1e-9,
        "velocity_relative_tolerance": 1e-6,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: owned_field_benchmark_report.py LastTest.log report.json")
    result = report(Path(sys.argv[1]).read_text(encoding="utf-8", errors="strict"))
    out = Path(sys.argv[2])
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, allow_nan=False))
