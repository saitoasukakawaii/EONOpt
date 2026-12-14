"""Check compiled mixed-unit space with the actual native design CLI."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from test_gui_parameters import fixture, gp


def gate(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: test_gui_parameters_native.py /path/to/eonopt_cli')
    cli = Path(sys.argv[1]).resolve(strict=True)
    cfg = fixture()
    cfg['parameters'][0]['scale'] = 'log'
    result = gp.compile_config(cfg)
    with tempfile.TemporaryDirectory(prefix='eonopt native space ') as folder:
        path = Path(folder)/'space.txt'
        path.write_bytes(result['space_text'].encode('ascii'))
        def design(method, count):
            completed = subprocess.run([str(cli), method, str(path), str(count), '42'],
                                       check=True, capture_output=True, text=True)
            return json.loads(completed.stdout)

        def normalize(point):
            gate(isinstance(point, list) and len(point) == 2, 'native parameter order/dimension')
            coords = []
            for value, meta in zip(point, result['parameters']):
                lo, hi = (meta['solver_values'][k] for k in ('lower', 'upper'))
                gate(math.isfinite(value) and lo*(1-1e-12) <= value <= hi*(1+1e-12),
                     'native physical bound mismatch')
                if meta['scale'] == 'log':
                    q = (math.log(value)-math.log(lo))/(math.log(hi)-math.log(lo))
                else:
                    q = (value-lo)/(hi-lo)
                gate(-1e-12 <= q <= 1+1e-12, 'normalized bound mismatch')
                coords.append(q)
            return coords

        n = 64
        points = design('lhs', n)
        gate(len(points) == n, 'native LHS row count')
        normalized = [normalize(p) for p in points]
        for j in range(2):
            bins = sorted(min(n-1, max(0, math.floor(n*p[j]))) for p in normalized)
            gate(bins == list(range(n)), 'native LHS normalized stratification mismatch')
        sobol = design('sobol-design', 8)
        gate(len(sobol) == 32, 'native Sobol row count')
        for p in sobol:
            normalize(p)
        print('GUI_PARAMETER_NATIVE mixed physical units, log/linear LHS and Sobol PASS')


if __name__ == '__main__':
    main()
