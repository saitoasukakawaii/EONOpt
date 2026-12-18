"""Observed shifts in linearly interpolated profile boundaries on nested grids."""
from bisect import bisect_left, bisect_right
import itertools
import math


def _crossing(a, b, samples, cutoff, origin, span):
    lo, hi = samples[a]['delta_chi2'], samples[b]['delta_chi2']
    if (lo < cutoff) == (hi < cutoff):
        return None
    t = (cutoff-lo)/(hi-lo)
    return tuple(((x-o) + t*(y-x))/s for x, y, o, s in zip(a, b, origin, span))


def _cuts(cell, samples, cutoff, origin, span):
    """Each edge is oriented toward increasing physical coordinates."""
    out = {}
    for k in range(2):
        for side in cell[1-k]:
            a, b = [((v, side) if k == 0 else (side, v)) for v in cell[k]]
            point = _crossing(a, b, samples, cutoff, origin, span)
            if point is not None:
                out[k, side] = point
    return out


def _distance(point, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(dx, dy)
    if not length:
        return math.dist(point, a)
    ux, uy = dx/length, dy/length
    t = min(length, max(0., (point[0]-a[0])*ux + (point[1]-a[1])*uy))
    return math.hypot(point[0]-a[0]-t*ux, point[1]-a[1]-t*uy)


def _joint_shift(cell, children, samples, cutoff, origin, span):
    old = _cuts(cell, samples, cutoff, origin, span)
    if len(old) == 4:
        return 'ambiguous_cell', None
    edges, graph = {}, {}
    for child in children:
        cuts = _cuts(child, samples, cutoff, origin, span)
        if not cuts:
            continue
        if len(cuts) != 2:
            return 'ambiguous_cell', None
        a, b = cuts.values()
        if a == b:
            return 'degenerate_segment', None
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
        for key, point in cuts.items():
            axis, side = key
            if side in cell[1-axis]:
                if key in edges:
                    return 'crossings_changed', None
                edges[key] = point
    if edges.keys() != old.keys() or bool(old) != bool(graph):
        return 'crossings_changed', None
    if not old:
        return None, None
    # Follow the new chain through this old cell. Reject branches and extra loops.
    start, end = edges.values()
    if start == end or any(len(v) != (1 if p in (start, end) else 2) for p,v in graph.items()):
        return 'degenerate_segment', None
    seen, stack = set(), [start]
    while stack:
        p = stack.pop()
        if p not in seen:
            seen.add(p)
            stack.extend(graph[p])
    if len(seen) != len(graph):
        return 'crossings_changed', None
    a, b = old.values()
    if a == b:
        return 'degenerate_segment', None
    # Include both endpoint motion along the original edges and interior bending.
    shift = max(math.dist(old[key], edges[key]) for key in old)
    return None, max(shift, max(_distance(p, a, b) for p in graph))


def _cells(axes):
    return itertools.product(*(zip(axis, axis[1:]) for axis in axes))


def _level(coarse, fine, samples, cutoff):
    origin = [axis[0] for axis in coarse]
    span = [axis[-1]-axis[0] for axis in coarse]
    largest = None
    for cell in _cells(coarse):
        subgrid = [axis[bisect_left(axis, lo):bisect_right(axis, hi)]
                   for axis, (lo, hi) in zip(fine, cell)]
        if len(cell) == 1:
            old = _crossing((cell[0][0],), (cell[0][1],), samples, cutoff, origin, span)
            cuts = [_crossing((a,), (b,), samples, cutoff, origin, span)
                    for a, b in zip(subgrid[0], subgrid[0][1:])]
            new = [pt for pt in cuts if pt is not None]
            if len(new) != int(old is not None):
                return 'crossings_changed', None
            shift = math.dist(old, new[0]) if new else None
        else:
            issue, shift = _joint_shift(cell, _cells(subgrid), samples, cutoff, origin, span)
            if issue:
                return issue, None
        if shift is not None:
            largest = max(largest or 0., shift)
    return ('no_crossing' if largest is None else None), largest


def assess(before, after, spec, step):
    """One complete pass is evidence of stability, never a numerical error bound."""
    axes = range(len(spec['widths']))
    coarse = [sorted({xy[k] for xy in before}) for k in axes]
    fine = [sorted({xy[k] for xy in after}) for k in axes]
    values = {p['delta_chi2'] for p in after.values()}
    levels = []
    for cutoff in spec['cutoffs']:
        shift = None
        if step['new_points'] != step['full_round_points']:
            issue = 'partial_round'
        elif None in values:
            issue = 'unresolved_fit'
        elif cutoff in values:
            issue = 'threshold_vertex'
        else:
            issue, shift = _level(coarse, fine, after, cutoff)
        status = issue or ('stable' if shift <= spec['stable_shift'] else 'moving')
        levels.append(dict(cutoff=cutoff, status=status, max_shift=shift))
    return dict(levels=levels, stable=all(v['status'] == 'stable' for v in levels))
