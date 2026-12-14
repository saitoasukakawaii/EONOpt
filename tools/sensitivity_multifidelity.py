"""Two-level paired Jansen moment-difference estimates and row budgets."""
from decimal import Decimal, localcontext
import math

MAX_ROWS = 100_000
MAX_CELLS = 1_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_layout(n, m, d, width):
    require(all(type(k) is int for k in (n, m, d, width)) and
            2 <= m <= n and 1 <= d <= 256 and 1 <= width <= 256 and
            n * (d + 2) <= MAX_ROWS and n * (d + 2) * max(d, width) <= MAX_CELLS,
            'invalid two-level design size')


def number(x):
    require(type(x) in (int, float) and math.isfinite(x), 'invalid response value')
    return Decimal.from_float(float(x))


def binary64(x):
    value = float(x)
    require(math.isfinite(value), 'unrepresentable statistic')
    require(x == 0 or value != 0., 'statistic underflow')
    return value


def budget(n, m, d, max_new_rows, cost_per_row, cost_budget):
    """Declared integer cost units; cap at the available paired low design."""
    check_layout(n, m, d, 1)
    require(all(type(x) is int and 0 <= x <= 10**15
                for x in (max_new_rows, cost_per_row, cost_budget)) and cost_per_row > 0,
            'invalid additional-row or cost budget')
    block = d + 2
    extra = min(n - m, max_new_rows // block, cost_budget // (block * cost_per_row))
    rows = extra * block
    return {'current_high_count': m, 'available_low_count': n,
            'affordable_high_count': m + extra, 'additional_high_rows': rows,
            'declared_cost_per_high_row': cost_per_row, 'declared_cost_budget': cost_budget,
            'estimated_additional_cost': rows * cost_per_row,
            'unused_cost_budget': cost_budget - rows * cost_per_row,
            'max_new_rows': max_new_rows, 'unused_row_budget': max_new_rows - rows,
            'status': 'all_low_blocks_paired' if n == m else
                      ('additional_blocks_affordable' if extra else 'budget_exhausted')}


def moments(y, n, d, k):
    # Matched prefixes of all blocks, not a prefix of the flattened table.
    base = y[:k] + y[n:n+k]
    anchor = base[0]
    centered = [v - anchor for v in base]
    mean = sum(centered) / (2 * k)
    variance = sum((v - mean)**2 for v in centered) / (2 * k)
    a, b = [], []
    for j in range(d):
        ab = y[(j+2)*n:(j+2)*n+k]
        a.append(sum((y[i]-v)**2 for i, v in enumerate(ab)) / (2*k))
        b.append(sum((y[n+i]-v)**2 for i, v in enumerate(ab)) / (2*k))
    return variance, a, b


def indices(value):
    variance, a, b = value
    if variance <= 0:
        return {'estimate': None, 'reason': 'nonpositive_variance'}
    if any(x < 0 for x in a+b):
        return {'estimate': None, 'reason': 'negative_squared_difference_moment'}
    try:
        result = {'variance': binary64(variance),
                  'first': [binary64(1-x/variance) for x in b],
                  'total': [binary64(x/variance) for x in a]}
    except (ValueError, OverflowError):
        return {'estimate': None, 'reason': 'unrepresentable_statistic'}
    return {'estimate': result, 'reason': None}


def corrected(full, matched, high):
    # Fixed unit-coefficient difference estimator on population variance
    # and the two squared-difference moments. Ratios are NOT unbiased.
    v, a, b = full
    vm, am, bm = matched
    vh, ah, bh = high
    return (vh+v-vm, [x+y-z for x,y,z in zip(ah,a,am)],
            [x+y-z for x,y,z in zip(bh,b,bm)])


def analyze(low, high, n, m, d):
    require(isinstance(low, list) and bool(low) and isinstance(low[0], list),
            'invalid low response table')
    width = len(low[0])
    check_layout(n, m, d, width)
    require(isinstance(high, list) and len(low) == n*(d+2) and len(high) == m*(d+2) and
            all(isinstance(r,list) and len(r) == width for table in (low,high) for r in table),
            'response table shape mismatch')
    reports = []
    with localcontext() as ctx:
        ctx.prec = 80
        for c in range(width):
            lo = [number(row[c]) for row in low]
            hi = [number(row[c]) for row in high]
            full, matched, direct = moments(lo,n,d,n), moments(lo,n,d,m), moments(hi,m,d,m)
            delta = [hi[b*m+i]-lo[b*n+i] for b in range(d+2) for i in range(m)]
            bias = sum(delta)/len(delta)
            rmse = (sum(x*x for x in delta)/len(delta)).sqrt()
            reports.append({'low_full': indices(full), 'low_matched': indices(matched),
                            'high_observed': indices(direct),
                            'high_corrected': indices(corrected(full,matched,direct)),
                            'paired_response_bias': binary64(bias),
                            'paired_response_rmse': binary64(rmse),
                            'paired_response_max_abs': binary64(max(map(abs,delta)))})
    return reports
