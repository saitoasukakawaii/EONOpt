"""Adaptive rectilinear profile grids and topology-preserving segment walks."""
import itertools
import math


def propose(points, tolerance):
    """Split wide axis intervals of resolved cells that straddle the cutoff."""
    axes = [sorted({key[k] for key in points}) for k in (0, 1)]
    add = [set(), set()]
    mixed = wide = 0
    for i, j in itertools.product(*(range(len(axis)-1) for axis in axes)):
        corners = {points[x,y]['inside'] for x,y in
                   itertools.product(axes[0][i:i+2], axes[1][j:j+2])}
        if corners != {True, False}:
            continue
        mixed += 1
        for k, pos in enumerate((i, j)):
            lo, hi = axes[k][pos:pos+2]
            if hi-lo > tolerance[k]:
                wide += 1
                mid = lo + (hi-lo)/2
                if lo < mid < hi:
                    add[k].add(mid)
    expanded = [sorted(set(axis) | extra) for axis, extra in zip(axes, add)]
    count = math.prod(map(len, expanded)) - len(points)
    return expanded, count, mixed, wide


def trace(segments):
    """Walk maximal chains, without pairing branches or snapping nearby points."""
    graph = {}
    for a, b in segments:
        a, b = tuple(a), tuple(b)
        if a != b:
            graph.setdefault(a, set()).add(b)
            graph.setdefault(b, set()).add(a)
    degree = {v: len(edges) for v, edges in graph.items()}
    paths = []
    for start in sorted(graph, key=lambda v: (degree[v] == 2, v)):
        while graph[start]:
            chain = [start]
            current = start
            while graph[current]:
                other = min(graph[current])
                graph[current].remove(other)
                graph[other].remove(current)
                chain.append(other)
                current = other
                if current == start or degree[current] != 2:
                    break
            paths.append({'vertices': list(map(list, chain)),
                          'closed': current == start and degree[start] == 2})
    return {'paths': paths, 'branch_vertices': [list(v) for v in sorted(graph) if degree[v] > 2]}


def refine(base, tolerance, rounds, point_limit, solve, geometry):
    samples = {tuple(p['coordinates']): p for p in base['points']}
    added = []
    history = []
    while True:
        axes, count, mixed, wide = propose(samples, tolerance)
        if not count:
            reason = 'precision_limit' if wide else 'width_reached' if mixed else 'no_resolved_crossing'
            break
        if len(history) == rounds:
            reason = 'round_limit'
            break
        if len(added) + count > point_limit:
            reason = 'point_limit'
            break
        for xy in itertools.product(*axes):
            if xy in samples:
                continue
            result = solve(xy)
            diff = result['chi2'] - base['baseline']['chi2']
            if diff < -1e-12:
                raise ValueError('conditional fit improves baseline; repeat baseline search')
            delta = max(0., diff) if result['resolved'] else None
            point = dict(result, coordinates=list(xy), delta_chi2=delta,
                         inside=None if delta is None else delta <= base['cutoff'])
            samples[xy] = point
            added.append(point)
        history.append({'new_points': count, 'shape': list(map(len, axes)), 'mixed_cells': mixed})
    region = geometry(dict(base, points=list(samples.values())))
    region.update(rounds=history, added_points=added, stop_reason=reason,
                  next_round_points=count, remaining_mixed_cells=mixed)
    return region
