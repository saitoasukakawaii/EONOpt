"""Paired-block sampling uncertainty for audited Morris/Jansen designs."""
from decimal import Decimal, DecimalException, localcontext
import math

import sensitivity_reference as reference

MAX_WORK = 12_000_000
MASK = (1 << 64) - 1


class SampleFailure(ValueError):
    """A valid resample has no representable statistic."""


class SplitMix64:
    """Explicit deterministic noncryptographic generator and unbiased indices."""
    def __init__(self, seed):
        self.state = seed

    def index(self, n):
        limit = (1 << 64) - ((1 << 64) % n)
        while True:
            self.state = (self.state + 0x9e3779b97f4a7c15) & MASK
            z = self.state
            z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK
            z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
            z ^= z >> 31
            if z < limit:
                return z % n


def controls(n, d, width, method, replicates, seed, confidence, prefixes):
    require = reference.require
    require(type(replicates) is int and 100 <= replicates <= 2000,
            'bootstrap replicates must be in 100..2000')
    require(type(seed) is int and 0 <= seed <= MASK, 'invalid bootstrap seed')
    require(type(confidence) in (float, int) and math.isfinite(confidence) and
            .5 <= confidence <= .999, 'invalid confidence level')
    if prefixes is None:
        prefixes = sorted({max(2, n // 4), max(2, n // 2), n})
    require(isinstance(prefixes, list) and 1 <= len(prefixes) <= 32 and
            all(type(k) is int and 2 <= k <= n for k in prefixes) and
            prefixes == sorted(set(prefixes)) and prefixes[-1] == n,
            'prefix counts must increase and end at the full count')
    work = (n * replicates + sum(prefixes)) * (d + (2 if method == 'sobol' else 1)) * width
    require(work <= MAX_WORK, 'sampling work budget exceeded; reduce replicates or design size')
    return prefixes, work


def prepare(method, n, points, table, params, levels):
    d, width = len(params), len(table[0])
    edges = reference.morris_edges(points, params, n, levels) if method == 'morris' else None
    data = []
    for col in range(width):
        y = [reference.number(row[col]) for row in table]
        if method == 'morris':
            data.append([[(y[i + 1] - y[i]) / delta for i, delta in group]
                         for group in edges])
        else:
            # Each block contains one paired A/B base row and its d hybrids.
            # Decompose variance into between-pair and within-pair variance.
            # Subtract a fixed anchor before forming centers for offset robustness.
            anchor = y[0]
            a = [v - anchor for v in y[:n]]
            b = [v - anchor for v in y[n:2*n]]
            centers = [(x + z) / 2 for x, z in zip(a, b)]
            within = [(x - z) ** 2 / 4 for x, z in zip(a, b)]
            da, db = [], []
            for j in range(d):
                ab = y[(j+2)*n:(j+3)*n]
                da.append([(y[i] - z) ** 2 for i, z in enumerate(ab)])
                db.append([(y[n+i] - z) ** 2 for i, z in enumerate(ab)])
            data.append((centers, within, da, db))
    return data


def stats(method, data, indices):
    k = len(indices)
    try:
        if method == 'morris':
            result = dict(mean=[], mean_absolute=[], standard_deviation=[])
            for effects in data:
                v = [effects[i] for i in indices]
                mean = sum(v) / k
                result['mean'].append(reference.binary64(mean))
                result['mean_absolute'].append(reference.binary64(sum(map(abs, v)) / k))
                result['standard_deviation'].append(reference.binary64(
                    (sum((x - mean) ** 2 for x in v) / (k - 1)).sqrt()))
            return result
        centers, within, da, db = data
        center = sum(centers[i] for i in indices) / k
        variance = sum(within[i] + (centers[i] - center) ** 2 for i in indices) / k
        if variance <= 0:
            raise SampleFailure('zero Sobol resample variance')
        v = reference.binary64(variance)
        if v == 0:
            raise SampleFailure('Sobol resample variance underflow')
        den = 2 * k * variance
        return {'variance': v,
                'first': [reference.binary64(1 - sum(row[i] for i in indices) / den) for row in db],
                'total': [reference.binary64(sum(row[i] for i in indices) / den) for row in da]}
    except (ValueError, OverflowError, DecimalException) as exc:
        raise SampleFailure(str(exc)) from exc


def flatten(estimate):
    return [x for key in estimate for x in
            ([estimate[key]] if key == 'variance' else estimate[key])]


def quantile(ordered, q):
    pos = q * (len(ordered) - 1)
    i = math.floor(pos)
    if i == len(ordered) - 1 or pos == i:
        return ordered[i]
    w = pos - i
    value = (1 - w) * ordered[i] + w * ordered[i + 1]
    reference.require(math.isfinite(value), 'nonfinite percentile')
    return value


def intervals(estimate, samples, confidence):
    alpha = (1 - confidence) / 2
    pairs = []
    for column in samples:
        column.sort()
        pairs.append([quantile(column, alpha), quantile(column, 1 - alpha)])
    out, pos = {}, 0
    for key, val in estimate.items():
        if key == 'variance':
            out[key] = pairs[pos]
            pos += 1
        else:
            out[key] = pairs[pos:pos + len(val)]
            pos += len(val)
    return out


def change(method, before, after):
    errors = []
    for key in before:
        a, b = before[key], after[key]
        if key == 'variance':
            a, b = [a], [b]
        for x, y in zip(a, b):
            scale = max(abs(x), abs(y), 1. if method == 'sobol' and key != 'variance' else 0.)
            errors.append(abs(x / scale - y / scale) if scale else 0.)
    return max(errors, default=0.)


def analyze(space, method, count, levels, names, points, table, *,
            replicates=400, seed=0, confidence=.95, prefixes=None):
    """No new model evaluations. Invalid bootstrap replicates are never dropped."""
    require = reference.require
    require(type(count) is int and count >= 2 and method in ('morris', 'sobol') and
            bool(names) and bool(table) and bool(table[0]), 'invalid sampling design')
    prefixes, work = controls(count, len(names), len(table[0]), method,
                              replicates, seed, confidence, prefixes)
    # Reuse the independent geometry/size validation, not a native reduction.
    reference.reconstruct(space, method, count, levels, names, points, table)
    params = reference.parameter_space(space, names)
    with localcontext() as ctx:
        ctx.prec = 80
        data = prepare(method, count, points, table, params, levels)
        estimates = [stats(method, x, range(count)) for x in data]
        samples = [[[] for _ in flatten(e)] for e in estimates]
        invalid = [0] * len(data)
        rng = SplitMix64(seed)
        for _ in range(replicates):
            # One shared resample across all responses and parameter columns.
            indices = [rng.index(count) for _ in range(count)]
            for j, item in enumerate(data):
                try:
                    row = flatten(stats(method, item, indices))
                except SampleFailure:
                    invalid[j] += 1
                    continue
                for col, value in zip(samples[j], row):
                    col.append(value)
        outputs = []
        for j, (item, estimate) in enumerate(zip(data, estimates)):
            history, previous = [], None
            for k in prefixes:
                try:
                    point = stats(method, item, range(k))
                    history.append({'count': k, 'estimate': point,
                                    'max_scaled_change': change(method, previous, point)
                                    if previous is not None else None})
                    previous = point
                except SampleFailure as exc:
                    history.append({'count': k, 'estimate': None, 'max_scaled_change': None,
                                    'reason': str(exc)})
                    previous = None
            # Do not estimate a conditional percentile by silently dropping
            # a degenerate replicate. Report it and withhold that output's CI.
            output = {'estimate': estimate, 'prefixes': history,
                      'valid_replicates': replicates - invalid[j],
                      'invalid_replicates': invalid[j],
                      'interval_status': 'unavailable_degenerate_resamples' if invalid[j] else
                          ('exploratory_small_sample' if count < 20 else 'estimated'),
                      'intervals': None if invalid[j] else intervals(estimate, samples[j], confidence)}
            outputs.append(output)
    return {'method': method, 'base_count': count, 'replicates': replicates, 'seed': seed,
            'confidence': confidence, 'prefix_counts': prefixes, 'work_units': work,
            'resampling_unit': 'paired_base_row' if method == 'sobol' else 'complete_trajectory',
            'rng': 'splitmix64-rejection-v1', 'percentile': 'linear-type7', 'outputs': outputs}
