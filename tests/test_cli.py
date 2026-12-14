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
    morris = cli("morris-design", space, 5, 42, 4)
    assert len(morris) == 15 and morris == cli("morris-design", space, 5, 42, 4)
    for i in range(0,len(morris),3):
        changed = []
        for a,b in zip(morris[i:i+2],morris[i+1:i+3]):
            indices = [j for j in range(2) if a[j]!=b[j]]
            assert len(indices)==1
            changed.extend(indices)
            assert abs(abs(a[indices[0]]-b[indices[0]])-2/3)<1e-14
        assert sorted(changed)==[0,1]
    values.write_text("\n".join(str(x-2*y) for x,y in morris))
    m=cli("morris-index",space,5,42,4,values)
    assert abs(m["mean"][0]-1)<1e-12 and abs(m["mean"][1]+2)<1e-12,m
    assert abs(m["mean_absolute"][1]-2)<1e-12 and max(m["standard_deviation"])<1e-12,m
    values.write_text("1\n2\n")
    assert subprocess.run([sys.argv[1],"morris-index",str(space),"5","42","4",str(values)],capture_output=True).returncode!=0
    print("CLI design and independent response exchange PASS")
