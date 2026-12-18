"""Budgeted rectilinear refinement shared by multiple profile cutoffs."""
from fractions import Fraction
import itertools
import math
import sys

import inverse_task as task

SCHEMA = 'eonopt.multilevel-refinement.v1'
MAX_LEVELS = 16


def validate_cutoffs(cutoffs):
    task.require(isinstance(cutoffs, list) and 1 <= len(cutoffs) <= MAX_LEVELS and
                 all(type(c) in (float, int) and 0 < c <= sys.float_info.max
                     for c in cutoffs), 'expected 1 to 16 finite positive cutoffs')
    values = list(map(float, cutoffs))
    task.require(values == sorted(set(values)), 'cutoffs must be strictly increasing')
    return values


def propose(samples, widths, cutoffs, budget):
    """Count resolved crossings, then buy entire grid lines at their marginal cost."""
    axes = [sorted({xy[k] for xy in samples}) for k in range(len(widths))]
    shape = list(map(len, axes))
    task.require(math.prod(shape) == len(samples), 'incomplete profile grid')
    targets = [dict(cutoff=c, mixed_cells=0, wide_cells=0, max_widths=[0.]*len(axes))
               for c in cutoffs]
    hits = [{} for _ in axes]
    incomplete = 0
    for index in itertools.product(*(range(n-1) for n in shape)):
        sides = [axis[i:i+2] for axis, i in zip(axes, index)]
        corners = [samples[xy]['delta_chi2'] for xy in itertools.product(*sides)]
        if None in corners:
            incomplete += 1
            continue
        low, high = min(corners), max(corners)
        # A value exactly on the cutoff is inside, just as in the sweep.
        mixed = [t for t in targets if low <= t['cutoff'] < high]
        if not mixed:
            continue
        spans = [b-a for a, b in sides]
        wide = [k for k, span in enumerate(spans) if span > widths[k]]
        for t in mixed:
            t['mixed_cells'] += 1
            t['wide_cells'] += int(bool(wide))
            t['max_widths'] = list(map(max, t['max_widths'], spans))
        for k in wide:
            i = index[k]
            hits[k][i] = hits[k].get(i, 0) + len(mixed)

    queues = []
    for axis, limit, counts in zip(axes, widths, hits):
        queue = []
        for i, count in counts.items():
            a, b = axis[i:i+2]
            mid = a + (b-a)/2
            if a < mid < b:
                # Exact ratios avoid overflow for very different physical scales.
                score = count * Fraction(b-a) / Fraction(limit)
                queue.append((score, -i, mid))
        queues.append(sorted(queue))
    full = math.prod(n+len(q) for n, q in zip(shape, queues)) - len(samples)
    minimum = min((len(samples)//shape[k] for k, q in enumerate(queues) if q), default=0)
    splits = [[] for _ in axes]
    added = 0
    while added < budget:
        choices = []
        for k, q in enumerate(queues):
            cost = (len(samples)+added)//shape[k]
            if q and cost <= budget-added:
                choices.append((q[-1][0]/cost, -k, cost))
        if not choices:
            break
        _, neg_k, cost = max(choices)
        k = -neg_k
        splits[k].append(queues[k].pop()[2])
        shape[k] += 1
        added += cost
    expanded = [sorted(axis + extra) for axis, extra in zip(axes, splits)]
    return expanded, dict(targets=targets, incomplete_cells=incomplete, splits=splits,
                          new_points=added, shape=shape, full_round_points=full,
                          minimum_new_points=minimum)


def refine(base, spec, solve, geometry):
    """Recompute priorities after every batch. The parent baseline stays fixed."""
    samples = {tuple(p['coordinates']): p for p in base['points']}
    history, added = [], []
    streak = 0
    monitor = 'stable_shift' in spec
    if monitor:
        import profile_stability as stability
    while True:
        remaining = spec['point_limit'] - len(added)
        axes, step = propose(samples, spec['widths'], spec['cutoffs'], remaining)
        if not step['full_round_points']:
            if any(t['wide_cells'] for t in step['targets']):
                reason = 'precision_limit'
            elif any(t['mixed_cells'] for t in step['targets']):
                reason = 'width_reached'
            else:
                reason = 'no_resolved_crossing'
            break
        if not step['new_points']:
            reason = 'point_limit'
            break
        if len(history) == spec['rounds']:
            reason = 'round_limit'
            break
        if streak >= 2:
            reason = 'stable_geometry'
            break
        if monitor:
            before = samples.copy()
        for xy in itertools.product(*axes):
            if xy in samples:
                continue
            fit = solve(xy)
            diff = fit['chi2'] - base['baseline']['chi2']
            task.require(diff >= -1e-12, 'conditional fit improves baseline; repeat baseline search')
            delta = max(0., diff) if fit['resolved'] else None
            point = dict(fit, coordinates=list(xy), delta_chi2=delta,
                         inside=None if delta is None else delta <= base['cutoff'])
            samples[xy] = point
            added.append(point)
        if monitor:
            step['stability'] = stability.assess(before, samples, spec, step)
            streak = streak + 1 if step['stability']['stable'] else 0
        history.append(step)

    points = [samples[key] for key in sorted(samples)]
    region = geometry(dict(base, points=points))
    if len(spec['widths']) == 2:
        region['added_points'] = added
    else:
        for bracket in region['brackets']:
            if base['cutoff'] not in spec['cutoffs']:
                bracket['status'] = 'not_targeted'
            elif bracket['status'] == 'round_limit':
                bracket['status'] = reason
    region.update(rounds=history, stop_reason=reason, targets=step['targets'],
                  unresolved_cells=step['incomplete_cells'], next_round_points=step['full_round_points'],
                  minimum_new_points=step['minimum_new_points'], new_points=len(added))
    if monitor:
        region['stability'] = dict(tolerance=spec['stable_shift'], consecutive=streak,
                                   levels=history[-1]['stability']['levels'] if history else [],
                                   skipped_next_points=step['new_points'] if reason == 'stable_geometry' else 0)
    return region
