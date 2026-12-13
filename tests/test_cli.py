import json
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as d:
    p = Path(d)
    space = p / "space.txt"
    space.write_text("x 0 1 linear\ny 0 1 linear\n")
    def cli(*args):
        return json.loads(subprocess.check_output([sys.argv[1], *map(str, args)], text=True))
    lhs = cli("lhs", space, 10, 12)
    assert len(lhs) == 10 and len({int(v[0]*10) for v in lhs}) == 10
    design = cli("sobol-design", space, 12000, 72)
    values = p / "values.txt"
    values.write_text("\n".join(str(x+2*y) for x, y in design))
    r = cli("sobol-index", space, 12000, 72, values)
    assert abs(r["first"][0]-.2) < .04 and abs(r["total"][1]-.8) < .04, r
    print("CLI design and independent response exchange PASS")
