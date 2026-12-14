"""Independent Morris/Jansen reductions from trusted physical points and rows."""
from decimal import Decimal, localcontext
import math

GRID_TOLERANCE = 5e-9


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    require(type(x) in (int, float) and math.isfinite(x), 'nonfinite numeric input')
    return Decimal.from_float(float(x))


def parameter_space(space, names):
    result = []
    for line in space.decode('utf-8').splitlines():
        if not line or line.startswith('#'):
            continue
        fields = line.split()
        require(len(fields) == 4, 'invalid parameter space row')
        name, a, b, scale = fields
        lower, upper = float(a), float(b)
        require(math.isfinite(lower) and math.isfinite(upper) and lower < upper,
                'invalid parameter bounds')
        require(scale in ('linear', 'log'), 'invalid parameter scale')
        if scale == 'log':
            require(lower > 0 and math.log(upper) > math.log(lower), 'invalid log bounds')
        else:
            require(math.isfinite(upper - lower), 'invalid linear width')
        result.append((name, lower, upper, scale))
    require([p[0] for p in result] == names and names and len(set(names)) == len(names),
            'parameter order mismatch')
    return result


def lattice(points, params, levels):
    rows = []
    for point in points:
        row = []
        for x, (_, lo, hi, scale) in zip(point, params):
            if x == lo:
                u = 0.
            elif x == hi:
                u = 1.
            elif scale == 'log':
                u = (math.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo))
            else:
                u = (x - lo) / (hi - lo)
            k = round(u * (levels - 1))
            require(0 <= k < levels and abs(u - k / (levels - 1)) <= GRID_TOLERANCE,
                    'Morris point off normalized lattice')
            row.append(k)
        rows.append(row)
    return rows


def morris_edges(points, params, count, levels):
    d = len(params)
    grid = lattice(points, params, levels)
    edges = [[] for _ in params]
    for t in range(count):
        start = t * (d + 1)
        visited = set()
        for i in range(start, start + d):
            changed = [j for j in range(d) if points[i][j] != points[i + 1][j]]
            require(len(changed) == 1, 'Morris edge must change exactly one physical coordinate')
            j = changed[0]
            a, b = grid[i][j], grid[i + 1][j]
            require(j not in visited and abs(b - a) == levels // 2,
                    'Morris repeated coordinate or invalid jump')
            require(all(grid[i][k] == grid[i + 1][k] for k in range(d) if k != j),
                    'Morris inconsistent lattice edge')
            visited.add(j)
            edges[j].append((i, Decimal(b - a) / Decimal(levels - 1)))
        require(len(visited) == d, 'Morris trajectory missing coordinate')
    return edges


def sobol_geometry(points, n, d):
    for j in range(d):
        for i in range(n):
            a, b, ab = points[i], points[n + i], points[(j + 2) * n + i]
            require(all(ab[k] == (b[k] if k == j else a[k]) for k in range(d)),
                    'Sobol mixed block geometry mismatch')


def binary64(x):
    value = float(x)
    require(math.isfinite(value), 'unrepresentable reference result')
    return value


def reconstruct(space, method, count, levels, names, points, table):
    """Recompute every output without a native CLI, RNG, or production estimator."""
    params = parameter_space(space, names)
    d = len(params)
    require(type(count) is int and count >= 2 and method in ('morris', 'sobol'),
            'invalid reference design')
    require((method == 'sobol' and levels is None) or
            (method == 'morris' and type(levels) is int and 4 <= levels <= 64 and levels % 2 == 0),
            'invalid reference levels')
    rows = count * (d + (2 if method == 'sobol' else 1))
    require(d <= 256 and rows <= 100000 and rows * d <= 1000000 and
            len(points) == len(table) == rows and 0 < len(table[0]) <= 256 and
            rows * len(table[0]) <= 1000000, 'reference size mismatch')
    width = len(table[0])
    for point, values in zip(points, table):
        require(len(point) == d and len(values) == width, 'reference row width mismatch')
        for x, (_, lo, hi, _) in zip(point, params):
            require(type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi,
                    'physical point outside bounds')
    with localcontext() as ctx:
        ctx.prec = 80
        if method == 'morris':
            edges = morris_edges(points, params, count, levels)
        else:
            sobol_geometry(points, count, d)
        results = []
        for col in range(width):
            y = [number(row[col]) for row in table]
            if method == 'morris':
                item = dict(mean=[], mean_absolute=[], standard_deviation=[])
                for group in edges:
                    ee = [(y[i + 1] - y[i]) / delta for i, delta in group]
                    avg = sum(ee) / count
                    item['mean'].append(binary64(avg))
                    item['mean_absolute'].append(binary64(sum(map(abs, ee)) / count))
                    item['standard_deviation'].append(binary64(
                        (sum((e - avg) ** 2 for e in ee) / (count - 1)).sqrt()))
            else:
                n = count
                avg = sum(y[:2 * n]) / (2 * n)
                variance = sum((v - avg) ** 2 for v in y[:2 * n]) / (2 * n)
                require(variance > 0, 'zero Sobol base variance')
                var = binary64(variance)
                require(var > 0, 'Sobol variance underflow')
                item = dict(first=[], total=[], variance=var)
                for j in range(d):
                    ab = y[(j + 2) * n:(j + 3) * n]
                    a = sum((v - z) ** 2 for v, z in zip(y[:n], ab))
                    b = sum((v - z) ** 2 for v, z in zip(y[n:2 * n], ab))
                    item['first'].append(binary64(1 - b / (2 * n * variance)))
                    item['total'].append(binary64(a / (2 * n * variance)))
            results.append(item)
    return results
