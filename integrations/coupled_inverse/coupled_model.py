"""Manufactured transient 0D-1D model adapter for the pinned acceptance case."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from multiscale_graph import compile_graph

END = .004


def observe(root):
    with (root/'fields.csv').open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['vessel']=='artery' and row['cell']=='0'
                and math.isclose(float(row['time_s']),END,rel_tol=0,abs_tol=1e-13)]
    if len(rows)!=1:
        raise ValueError('expected one final first-cell observation')
    values=[float(rows[0][k]) for k in ('pressure_pa','flow_m3_s')]
    if not all(map(math.isfinite,values)):
        raise ValueError('nonfinite coupled response')
    return values


def main():
    if len(sys.argv)!=2:
        raise SystemExit('usage: coupled_model.py /absolute/eon-multiscale')
    runner=Path(sys.argv[1]).resolve(strict=True)
    params=json.loads(Path('parameters.json').read_text())
    resistance=params['inlet_R']
    if set(params)!={'inlet_R'} or type(resistance) not in (int,float) or not .07<=resistance<=.23:
        raise ValueError('invalid fixture resistance')
    graph=json.loads(Path('graph.eon').read_text())
    node=[n for n in graph['nodes'] if n['id']=='inR' and n['type']=='R']
    if len(node)!=1:
        raise ValueError('fixture resistance target mismatch')
    node[0]['params']['R']=resistance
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
