#!/usr/bin/env python3
"""Independent raw-trace audit for the pinned native cardiovascular inverse."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

DT = 1 / 2048
STEPS = 32
HEADER = ["case", "channel", "unit", "start_s", "end_s", "predicted", "observed"]
PORTS = [("left_inward_volume", "m3"), ("right_inward_volume", "m3")]
SCHEMA = {
    "0d_holdout": PORTS + [("storage_pressure", "Pa")],
    "1d_holdout": PORTS,
    "joint_holdout": PORTS + [("proximal_pressure", "Pa"), ("distal_pressure", "Pa")],
}
PINS = {
    "EONCardio0D": "6a51251bdda11715cf088599f8a9e49599390d92",
    "EONCardio1D": "ce75ed84eacad0c748fb12b10b956e4a4418c84e",
    "EONCardioCoupling": "0a01e1a7c8cad56e9360a4c028d95939e3bd432e",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def equal(a, b, rel=1e-10, abs_=1e-20):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def load(path, schemas):
    data = {name: [] for name in schemas}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames == HEADER, "invalid raw trace header")
        for row in reader:
            check(set(row) == set(HEADER), "invalid raw trace row width")
            name = row["case"]
            check(name in schemas, "unexpected scenario")
            slots = schemas[name]
            index = len(data[name])
            k, j = divmod(index, len(slots))
            channel, unit = slots[j]
            end = (k + 1) * DT
            start = k * DT if unit == "m3" else end
            check(k < STEPS and (row["channel"], row["unit"]) == (channel, unit)
                  and float(row["start_s"]) == start and float(row["end_s"]) == end,
                  "duplicate or misaligned observation")
            p, y = float(row["predicted"]), float(row["observed"])
            check(math.isfinite(p) and math.isfinite(y), "nonfinite raw observation")
            data[name].append((p, y, unit))
    for name, slots in schemas.items():
        check(len(data[name]) == STEPS * len(slots), "incomplete trace " + name)
    return data


def mse(rows):
    return math.fsum(((p - y) / (1e-9 if u == "m3" else 100.0)) ** 2
                     for p, y, u in rows) / len(rows)


def receipts(log):
    result = {}
    for line in log.splitlines():
        marker = next((m for m in ("CARDIO_INVERSE ", "CARDIO_DISCREPANCY ") if m in line), None)
        if marker is None:
            continue
        tail = line.split(marker, 1)[1].strip()
        check(tail.endswith(" PASS"), "missing complete receipt")
        pairs = [v.split("=", 1) for v in tail[:-5].split()]
        fields = dict(pairs)
        check(len(fields) == len(pairs), "duplicate receipt field")
        kind = fields.pop("kind", "discrepancy")
        check(kind not in result, "duplicate test receipt")
        nums = {k: float(v) for k, v in fields.items()}
        check(all(math.isfinite(v) for v in nums.values()), "nonfinite receipt")
        result[kind] = nums
    check(set(result) == {"0d", "1d", "joint", "discrepancy"}, "incomplete native inverse receipts")
    return result


def audit(root, log):
    result = receipts(log)
    hashes = {}
    for kind in ("0d", "1d", "joint"):
        f = root / (kind + ".csv")
        name = kind + "_holdout"
        rows = load(f, {name: SCHEMA[name]})[name]
        m = result[kind]
        check(equal(mse(rows), m["heldout"]), "held-out metric mismatch: " + kind)
        errors = []
        if kind in ("0d", "joint"):
            check(m["truth_R"] == 1.37 and m["R"] > 0., "invalid resistance receipt")
            errors.append(abs(m["R"] / m["truth_R"] - 1.))
        if kind in ("1d", "joint"):
            check(equal(m["truth_E_pa"], 826000.) and m["E_pa"] > 0., "invalid stiffness receipt")
            errors.append(abs(m["E_pa"] / m["truth_E_pa"] - 1.))
        check(equal(max(errors), m["parameter_error"], abs_=1e-14), "parameter recovery mismatch")
        limit = {"0d": 1e-5, "1d": 1e-4, "joint": .003}[kind]
        reduction = {"0d": 1e-8, "1d": 1e-6, "joint": 1e-4}[kind]
        max_calls = 400 if kind == "joint" else 100
        check(m["parameter_error"] < limit and 0 <= m["final"] < reduction * m["initial"]
              and m["evaluations"].is_integer() and 0 < m["evaluations"] <= max_calls
              and 0 <= m["mass"] < (1e-12 if kind == "joint" else 1e-13),
              "inverse acceptance: " + kind)
        if kind == "joint":
            check(0 <= m["junction"] < 1e-12 and 0 <= m["heldout"] < 1e-3 * m["heldout_initial"],
                  "joint conservation/holdout gate")
        else:
            check(m["heldout"] < (1e-9 if kind == "0d" else 1e-6), "held-out inverse gate")
        hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()

    train = ["discrepancy_train_" + str(i) for i in (80, 90, 110, 120)]
    raw = ["discrepancy_raw_" + str(i) for i in (95, 105)]
    corrected = ["discrepancy_corrected_" + str(i) for i in (95, 105)]
    f = root / "discrepancy.csv"
    data = load(f, {name: PORTS for name in train + raw + corrected})
    differences = [[y - p for p, y, _ in data[t]] for t in train]
    means = [math.fsum(x) / len(train) for x in zip(*differences)]
    trace = math.fsum((d - m) ** 2 for ds in differences for d, m in zip(ds, means)) / (len(train) - 1)
    for l, c in zip(raw, corrected):
        for (p, y, u), (v, yy, uu), bias in zip(data[l], data[c], means):
            check(y == yy and u == uu and equal(p + bias, v), "held-out correction or target mismatch")
    before, after = (math.fsum(mse(data[t]) for t in names) for names in (raw, corrected))
    m = result["discrepancy"]
    check(m["levels"] == 2 and m["training"] == len(train) and m["heldout"] == len(raw)
          and equal(trace, m["discrepancy_trace_m6"], abs_=1e-36)
          and m["measurement_variance_m6"] == 4e-20
          and equal(before, m["raw"]) and equal(after, m["corrected"])
          and 0 <= after < before, "paired discrepancy reconstruction")
    hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return {"schema_version": 1, "scope": "synthetic native 0D/1D; no matched 3D model or clinical validation",
            "pinned_sources": PINS, "metrics": result, "trace_sha256": hashes}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: cardio_inverse_report.py build_directory report.json")
    root = Path(sys.argv[1])
    report = audit(root, (root / "Testing/Temporary/LastTest.log").read_text(encoding="utf-8"))
    with Path(sys.argv[2]).open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(report, allow_nan=False))
