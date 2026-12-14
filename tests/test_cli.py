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
    # A single ordered native design is reused for two distinct outputs.
    table = p / "responses.txt"
    table.write_text("\n".join(f"{x+2*y} {3*x-y}" for x,y in design))
    multi = cli("sobol-index-multi", space, 12000, 72, table)
    assert multi["row_count"] == len(design) and multi["response_count"] == 2
    assert multi["results"][0] == r
    values.write_text("\n".join(str(3*x-y) for x,y in design))
    assert multi["results"][1] == cli("sobol-index",space,12000,72,values)
    assert abs(multi["results"][1]["total"][0]-.9)<.04
    table.write_text("\n".join(f"{x-2*y} {-3*x+4*y}" for x,y in morris))
    multi = cli("morris-index-multi",space,5,42,4,table)
    assert multi["row_count"] == 15 and multi["response_count"] == 2
    assert multi["results"][0] == m
    assert abs(multi["results"][1]["mean"][0]+3)<1e-12
    assert abs(multi["results"][1]["mean"][1]-4)<1e-12
    assert max(multi["results"][1]["standard_deviation"])<1e-12
    def rejects(mode, n, seed, path, *extra):
        proc = subprocess.run([sys.argv[1],mode,str(space),str(n),str(seed),
                               *map(str,extra),str(path)],capture_output=True,text=True)
        assert proc.returncode != 0 and not proc.stdout, proc
    rows = ["1 2"]*15
    for malformed in [rows[:-1], rows+["1 2"], ["1"]+rows[1:],
                      ["nan 2"]+rows[1:], ["1 2junk"]+rows[1:],
                      ["1 1e999"]+rows[1:], [""]+rows[1:],
                      [" ".join(["1"]*257)]*15]:
        table.write_text("\n".join(malformed))
        rejects("morris-index-multi",5,42,table,4)
    # Constant outputs cannot produce a Sobol estimate; fail before any JSON.
    table.write_text("\n".join(f"{x+2*y} 1" for x,y in design))
    rejects("sobol-index-multi",12000,72,table)
    rejects("sobol-index-multi",1000001,72,table)
    print("CLI design and independent multi-response exchange PASS")
