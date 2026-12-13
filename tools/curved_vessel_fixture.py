#!/usr/bin/env python3
"""Bend the upstream conforming polygonal tube into a synthetic vascular phantom.

The same piecewise axial shear is applied to fluid and wall nodes. It
preserves volume orientation and matching interface triangles. End planes
and the inlet profile are unchanged. This is not patient-derived anatomy.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path


def bend_mesh(path, length, amplitude):
    lines = path.read_text().splitlines()
    begin = lines.index("$Nodes")
    end = lines.index("$EndNodes")
    for i in range(begin + 2, end):
        node, x, y, z = lines[i].split()
        x, y, z = map(float, (x, y, z))
        shift = 0.0 if x == 0.0 or x == length else amplitude * math.sin(math.pi*x/length)**2
        lines[i] = f"{node} {x:.17g} {y+shift:.17g} {z:.17g}"
    path.write_text("\n".join(lines)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sectors", type=int, default=10)
    p.add_argument("--axial", type=int, default=4)
    p.add_argument("--bend", type=float, default=.35)
    a = p.parse_args()
    if not math.isfinite(a.bend) or not 0 < a.bend < 1:
        p.error("bend must be finite and in (0,1)")
    a.output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location("pinned_tube_generator", a.upstream/"cases/fsi/generate_tube.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    case = module.generate(a.output, sectors=a.sectors, axial=a.axial, radial=1, radius=1., thickness=.2, length=4., wall_layers=1)
    for name in ("fluid.msh", "solid.msh"):
        bend_mesh(a.output/name, 4., a.bend)
    metadata = json.loads((a.output/"geometry.json").read_text())
    metadata.update(kind="synthetic_curved_tube", centerline_y_amplitude=a.bend, patient_derived=False)
    (a.output/"geometry.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(case)

if __name__ == "__main__":
    main()
