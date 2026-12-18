"""Compare sampled profile regions at several cutoffs with one evidence replay."""
from pathlib import Path

import inverse_task as task
import profile_likelihood as profile
import profile_multilevel as multi
import profile_regions as regions

SCHEMA = 'eonopt.profile-sweep.v1'


def _samples(root):
    """Replay once. A joint refinement stores only its additional samples."""
    if not (root/'refinement.json').exists():
        base = profile.build(root)
        task.require(base['baseline_valid'], 'unreliable profile baseline')
        return base, base['points'], None

    result = regions.build(root)
    parent = Path(result['refinement']['parent'])
    base = task.verify(task.read(parent/'profile.json'), 'view_sha256')
    task.require(base['view_sha256'] == result['source_view_sha256'], 'parent profile changed')
    region = result['region']
    points = (region['points'] if len(base['axis_order']) == 1 else
              base['points'] + region['added_points'])
    return base, points, result


def _intervals(points, cutoff):
    crossings = []
    for a, b in regions.brackets(points):
        lo, hi = a['coordinates'][0], b['coordinates'][0]
        d = a['delta_chi2']
        t = (cutoff - d) / (b['delta_chi2'] - d)
        crossings.append(dict(lower=lo, upper=hi, lower_inside=a['inside'],
                              estimate=hi if t == 1 else lo + t * (hi - lo)))
    return dict(components=profile.components(points), crossings=crossings)


def _link(components, previous, joint):
    """Nested masks cannot split a component. Track one member per old component."""
    for group in components:
        group['previous'] = []
    if joint:
        owners = {tuple(index): group for group in components for index in group['indices']}
        for i, old in enumerate(previous):
            owners[tuple(old['indices'][0])]['previous'].append(i)
    else:
        pos = 0
        for i, old in enumerate(previous):
            while components[pos]['last'] < old['first']:
                pos += 1
            components[pos]['previous'].append(i)


def _levels(points, joint, cutoffs):
    previous, accepted = [], 0
    for cutoff in cutoffs:
        classified = []
        for p in points:
            d = p['delta_chi2']
            classified.append(dict(coordinates=p['coordinates'], delta_chi2=d,
                                   inside=None if d is None else d <= cutoff))
        if joint:
            geometry = regions.joint(dict(points=classified, cutoff=cutoff))
            # Share the grid across levels. Paths already encode the segments.
            level = {k: geometry[k] for k in ('components', 'paths', 'branch_vertices',
                                             'ambiguous_cells', 'incomplete_cells')}
        else:
            level = _intervals(classified, cutoff)
        count = sum(p['inside'] is True for p in classified)
        _link(level['components'], previous, joint)
        yield dict(level, cutoff=cutoff, inside_count=count, newly_inside=count - accepted)
        previous, accepted = level['components'], count


def build(root, cutoffs):
    values = multi.validate_cutoffs(cutoffs)
    base, samples, refinement = _samples(Path(root).resolve(strict=True))
    points = sorted(samples, key=lambda p: p['coordinates'])
    names = base['axis_order']
    axes = [sorted({p['coordinates'][i] for p in points}) for i in range(len(names))]
    deltas = [p['delta_chi2'] for p in points]
    body = dict(schema=SCHEMA, qualification='sampled_profile_cutoff_sweep',
                source=dict(profile_sha256=base['view_sha256'],
                            refinement_sha256=refinement['view_sha256'] if refinement else None,
                            original_cutoff=base['cutoff']),
                baseline_chi2=base['baseline']['chi2'], axis_order=names, axes=axes,
                delta_chi2=deltas, unresolved_count=deltas.count(None),
                levels=list(_levels(points, len(names) == 2, values)),
                scope='Fixed samples and baseline. Gaps remain unresolved. Linear crossings '
                      'are estimates. No guarantee of coverage or unseen components.')
    if refinement and refinement['refinement']['schema'] == multi.SCHEMA:
        region, spec = refinement['region'], refinement['refinement']
        body['refinement'] = dict(widths=spec['widths'], cutoffs=spec['cutoffs'],
                                  new_points=region['new_points'], rounds=len(region['rounds']),
                                  model_callbacks=refinement['model_callbacks'],
                                  callback_upper_bound=spec['callback_upper_bound'],
                                  stop_reason=region['stop_reason'])
        targets = {t['cutoff']: t for t in region['targets']}
        for level in body['levels']:
            level['refinement_target'] = targets.get(level['cutoff'])
        if 'stability' in region:
            body['refinement']['stability'] = region['stability']
    return task.seal(body, 'view_sha256')
