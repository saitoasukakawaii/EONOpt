"""Design a bounded profile grid from the audited training Jacobian of a local inverse task."""
import argparse
import math
from pathlib import Path

import gui_view as gui
import inverse_task as task
import inverse_workbench as workbench
import profile_likelihood as profile

SCHEMA = 'eonopt.profile-design.v1'
require = task.require


def _dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def _remove(v, q):
    for _ in range(2):
        coeff = _dot(v, q)
        for j, x in enumerate(q):
            v[j] -= coeff*x


def _basis(columns, threshold):
    """Pivoted, reorthogonalized MGS with one absolute threshold for every subset."""
    work = [list(c) for c in columns]
    while work:
        norms = [math.hypot(*v) for v in work]
        scale = max(norms)
        if scale <= threshold:
            return
        q = [v/scale for v in work.pop(norms.index(scale))]
        yield q
        for v in work:
            _remove(v, q)


def _residuals(columns, fixed, threshold):
    """Project out every other fitted parameter, without forming normal equations."""
    result = [columns[i][:] for i in fixed]
    for q in _basis([c for i, c in enumerate(columns) if i not in fixed], threshold):
        for v in result:
            _remove(v, q)
    return result


def diagnose(params, jacobian, relative_threshold, axes=None):
    names = [p['name'] for p in params]
    require(len(jacobian) == len(names) and jacobian and jacobian[0] and
            all(len(c) == len(jacobian[0]) for c in jacobian), 'invalid sensitivity shape')
    if axes is not None:
        require(isinstance(axes, list) and 1 <= len(axes) <= 2 and
                all(isinstance(k, str) and k in names for k in axes) and
                len(set(axes)) == len(axes), 'expected one or two distinct parameter names')
    columns = [[v*(p['upper']-p['lower']) for v in c] for p, c in zip(params, jacobian)]
    norms = [math.hypot(*c) for c in columns]
    require(all(map(math.isfinite, norms)), 'nonfinite scaled sensitivity')
    threshold = max(norms)*relative_threshold
    # Compress long response vectors once. Subsequent projections have at most n rows.
    basis = list(_basis(columns, threshold))
    compact = [[_dot(v, q) for q in basis] for v in columns]
    rows = []
    for i, name in enumerate(names):
        residual, = _residuals(compact, [i], threshold)
        strength = math.hypot(*residual)
        status = ('weak_column' if norms[i] <= threshold else
                  'compensated' if strength <= threshold else 'independent')
        rows.append(dict(name=name, scaled_norm=norms[i], conditional_norm=strength,
                         status=status, bound=params[i]['bound']))

    def priority(i):
        # Among tied unresolved parameters prefer a strong but compensated signal.
        strength = rows[i]['conditional_norm']
        return (strength if strength > threshold else 0., -norms[i], i)

    if axes is None:
        order = sorted(range(len(names)), key=priority)
        first = order[0]
        selected = [first]
        if len(order) > 1:
            # Holding a compensator fixed restores sensitivity to the first parameter.
            impact = {}
            for j in order[1:]:
                v, _ = _residuals(compact, [first, j], threshold)
                impact[j] = math.hypot(*v)
            best = max(impact.values())
            selected.append(next(j for j in order[1:] if best-impact[j] <= threshold))
        axes = [names[i] for i in selected]

    fixed = [i for i, name in enumerate(names) if name in axes]
    joint = _residuals(compact, fixed, threshold)
    strengths = [math.hypot(*v) for v in joint]
    cosine = None
    if len(fixed) == 2 and min(strengths) > threshold:
        normalized = [[x/s for x in v] for v, s in zip(joint, strengths)]
        cosine = max(-1., min(1., _dot(*normalized)))
    return dict(data_rank=len(basis), nullity=len(names)-len(basis), threshold=threshold,
                parameters=rows, axis_order=[names[i] for i in fixed],
                axis_norms=strengths, axis_cosine=cosine)


def _candidates(p, strength, cutoff, threshold, size):
    """Keep the full range and fitted center, then resolve the local cutoff scale."""
    lo, hi, center = p['lower'], p['upper'], p['recovered']
    width = hi-lo
    grid = {lo, center, hi}
    if len(grid) == 2:
        grid.add(lo + width/2)
    preferred = []
    if strength > threshold:
        radius = min(1., math.sqrt(cutoff)/strength)*width
        preferred = [x for x in (center-radius, center+radius) if lo < x < hi and x not in grid]
    first = sorted(grid)
    extras = []
    while len(grid) < size:
        if preferred:
            x = preferred.pop(0)
        else:
            points = sorted(grid)
            gaps = [(b-a, a+(b-a)/2) for a, b in zip(points, points[1:])
                    if a < a+(b-a)/2 < b]
            if not gaps:
                break
            x = max(gaps, key=lambda pair: pair[0])[1]
        extras.append(x)
        grid.add(x)
    return first, extras


def design(params, diagnosis, options, ntrain, cutoff, cap, size):
    selected = [p for p in params if p['name'] in diagnosis['axis_order']]
    baseline = options['budget'] * ntrain
    cost = ntrain if len(selected) == len(params) else baseline
    limit = min(4096, (cap-baseline)//cost)
    grid, extras = {}, {}
    for p, strength in zip(selected, diagnosis['axis_norms']):
        grid[p['name']], extras[p['name']] = _candidates(
            p, strength, cutoff, diagnosis['threshold'], size)
    count = math.prod(map(len, grid.values()))
    require(count <= limit, f'profile anchors require at least {baseline+count*cost} callbacks')
    # Adding one coordinate requires a complete line of conditional fits.
    while True:
        choices = [k for k in grid if extras[k] and count + count//len(grid[k]) <= limit]
        if not choices:
            break
        key = min(choices, key=lambda k: len(grid[k]))
        count += count//len(grid[key])
        grid[key].append(extras[key].pop(0))
    return dict(schema=profile.REQUEST, axes={k: sorted(v) for k, v in grid.items()},
                starts=[[p['recovered'] for p in params]], cutoff=cutoff,
                max_model_callbacks=cap)


def build(root, cutoff, max_model_callbacks, axes=None, axis_points=5):
    require(type(cutoff) in (float, int) and math.isfinite(cutoff) and cutoff > 0,
            'positive finite cutoff required')
    require(type(max_model_callbacks) is int and 1 <= max_model_callbacks <= 1000000,
            'invalid profile callback cap')
    require(type(axis_points) is int and 3 <= axis_points <= 64, 'invalid axis point limit')
    root = Path(root).resolve(strict=True)
    source = workbench.build(root)
    require(source['completion']['stationary'], 'stationary inverse task required')
    report = workbench.bound(root/'run/inverse_report.json', source['source']['report_sha256'])
    plan, state = task.load(root)
    require(state['state_sha256'] == source['source']['state_sha256'], 'inverse task changed')
    info = source['identifiability']
    params = source['parameters']
    diagnosis = diagnose(params, report['physical_weighted_sensitivity_columns'],
                         info['relative_threshold'], axes)
    require(diagnosis['data_rank'] == info['data_rank'], 'sensitivity rank disagrees with audit')
    request = design(params, diagnosis, plan['options'], len(source['experiments']['train']),
                     cutoff, max_model_callbacks, axis_points)
    preview, _ = profile.preview(plan['problem_path'], request)
    require(all(preview['inverse'][k] == plan[k] for k in ('identity', 'runtime')),
            'inverse problem changed during design')
    body = dict(schema=SCHEMA, qualification='local_training_sensitivity_design',
                source_view_sha256=source['view_sha256'], warnings=source['warnings'],
                selection='automatic' if axes is None else 'explicit', diagnosis=diagnosis,
                axis_points=axis_points, request=request, plan_sha256=preview['plan_sha256'],
                callback_upper_bound=preview['callback_upper_bound'],
                scope='Local weighted training derivatives at the regularized fit. Free directions '
                      'ignore active bounds. No global identifiability or coverage guarantee. '
                      'The new profile requires separate review and approval.')
    return task.seal(body, 'view_sha256')


def export(request, view, output):
    kind, _ = gui.resolve_request(request, output)
    require(kind == 'profile-design', 'expected a profile-design request')
    payload = gui.verify(request, view)['payload']
    gui.publish(output, payload['request'])
    return payload['plan_sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('request', 'view', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    try:
        print(export(args.request, args.view, args.output))
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
