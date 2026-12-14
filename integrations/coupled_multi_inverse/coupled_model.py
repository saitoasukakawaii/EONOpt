"""New two-resistance transient 0D-1D acceptance adapter."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from multiscale_graph import compile_graph

END = .012
TIMES = (.004, .012)
CELLS = (0, 19)
BOUNDS = {'inlet_R':(.07,.23), 'outlet_R':(.12,.38)}


def observe(root):
    with (root/'fields.csv').open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['vessel']=='artery']
    values=[]
    for time in TIMES:
        for cell in CELLS:
            hits=[r for r in rows if int(r['cell'])==cell and
                  math.isclose(float(r['time_s']),time,rel_tol=0,abs_tol=1e-13)]
            if len(hits)!=1:
                raise ValueError('expected one observation at declared time/cell')
            values.extend(float(hits[0][k]) for k in ('pressure_pa','flow_m3_s'))
    if not all(map(math.isfinite,values)):
        raise ValueError('nonfinite coupled response')
    return values


def main():
    if len(sys.argv)!=2:
        raise SystemExit('usage: coupled_model.py /absolute/eon-multiscale')
    runner=Path(sys.argv[1]).resolve(strict=True)
    params=json.loads(Path('parameters.json').read_text())
    if set(params)!=set(BOUNDS) or any(type(params[k]) not in (int,float) or
            not lo<=params[k]<=hi for k,(lo,hi) in BOUNDS.items()):
        raise ValueError('invalid fixture resistance vector')
    graph=json.loads(Path('graph.eon').read_text())
    for name,node_id in [('inlet_R','inR'),('outlet_R','outR')]:
        nodes=[n for n in graph['nodes'] if n['id']==node_id and n['type']=='R']
        if len(nodes)!=1:
            raise ValueError('fixture resistance target mismatch')
        nodes[0]['params']['R']=params[name]
    manifest=compile_graph(graph)
    Path('manifest.json').write_text(json.dumps(manifest,allow_nan=False),encoding='utf-8')
    out=Path('native')
    subprocess.run([str(runner),'manifest.json',str(out)],check=True,timeout=60)
    # The separate upstream arithmetic audit consumes native raw ledger,
    # exchanges, interface and cell fields, not optimizer residuals.
    checked=subprocess.check_output([sys.executable,'-E','-s','audit_multiscale_gui.py',str(out)],
                                    text=True,timeout=30)
    Path('native-audit.json').write_text(checked,encoding='utf-8')
    Path('responses.json').write_text(json.dumps({'responses':observe(out)},allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
