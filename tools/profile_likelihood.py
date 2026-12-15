"""Budgeted data-only profile likelihood for trusted schema-1 inverse models."""
import argparse
import itertools
import math
from pathlib import Path
import re

from calibration import calibrate
import eonopt_run as runner
import inverse_task as task

require = task.require
SCHEMA = 'eonopt.profile-likelihood.v1'
REQUEST = 'eonopt.profile-request.v1'


def layout(p, axes, starts, cutoff):
    names = p['names']
    require(isinstance(axes, dict) and 1 <= len(axes) <= 2 and set(axes) <= set(names),
            'one or two named axes required')
    require(type(cutoff) in (int, float) and math.isfinite(cutoff) and cutoff > 0,
            'positive delta chi-square cutoff required')
    require(isinstance(starts, list) and 1 <= len(starts) <= 16, 'invalid starts')
    starts = [runner.numeric(x, len(names)) for x in starts]
    require(len(set(map(tuple, starts))) == len(starts) and
            all(lo <= v <= hi for x in starts for lo, v, hi in zip(p['lower'], x, p['upper'])),
            'duplicate or out-of-bounds start')
    fixed = [i for i, k in enumerate(names) if k in axes]
    grids = []
    for i in fixed:
        raw = axes[names[i]]
        require(isinstance(raw, list) and 2 <= len(raw) <= 256, 'invalid grid size')
        grid = runner.numeric(raw, len(raw))
        require(grid == sorted(set(grid)) and p['lower'][i] <= grid[0] < grid[-1] <= p['upper'][i],
                'grid must increase within bounds')
        grids.append(grid)
    count = math.prod(map(len, grids))
    free = [i for i in range(len(names)) if i not in fixed]
    seeds = list(dict.fromkeys(tuple(x[i] for i in free) for x in starts))
    require(count * len(seeds) <= 4096, 'too many conditional fits')
    budget = p['options']['budget']
    calls = budget * len(starts) + count * len(seeds) * (budget if free else 1)
    return fixed, free, grids, starts, seeds, calls


def fit(p, residual, fixed, free, seeds):
    opts = p['options']
    trials = []

    def expand(values):
        x = [None] * len(p['names'])
        for i, v in fixed.items():
            x[i] = v
        for i, v in zip(free, values):
            x[i] = v
        return x

    for seed in seeds:
        if free:
            result = calibrate(lambda y: residual(expand(y)), list(seed),
                               [p['lower'][i] for i in free], [p['upper'][i] for i in free],
                               budget=opts['budget'], step=opts['fd_step'],
                               tolerance=opts['gradient_tolerance'], max_iterations=opts['iterations'],
                               min_unit_step=0.)
            x = expand(result['parameters'])
            chi2 = 2 * result['objective']
            reason, calls = result['reason'], result['evaluations']
        else:
            x = expand([])
            chi2 = math.fsum(v*v for v in residual(x))
            reason, calls = 'fixed', 1
        require(math.isfinite(chi2), 'nonfinite chi-square')
        trials.append(dict(start=expand(seed), parameters=x, chi2=chi2, reason=reason, evaluations=calls))
    best = min(range(len(trials)), key=lambda i: (trials[i]['chi2'],
                                                trials[i]['reason'] not in ('fixed', 'converged')))
    winner = trials[best]
    return {'trials': trials, 'best_index': best, 'chi2': winner['chi2'],
            'resolved': winner['reason'] in ('converged', 'fixed')}


def components(points):
    """Connected runs of accepted samples, without interpolating missing crossings."""
    runs = []
    for i, pt in enumerate(points):
        if pt['inside'] is not True:
            continue
        if not i or points[i-1]['inside'] is not True:
            runs.append({'first': pt['coordinates'][0], 'left': 'grid_edge' if not i else
                         'unresolved' if points[i-1]['inside'] is None else 'outside'})
        if i+1 == len(points) or points[i+1]['inside'] is not True:
            runs[-1].update(last=pt['coordinates'][0], right='grid_edge' if i+1 == len(points)
                            else 'unresolved' if points[i+1]['inside'] is None else 'outside')
    return runs


def analyze(p, axes, starts, cutoff, residual):
    fixed, free, grids, starts, seeds, _ = layout(p, axes, starts, cutoff)
    baseline = fit(p, residual, {}, range(len(p['names'])), starts)
    points = []
    for coords in itertools.product(*grids):
        point = fit(p, residual, dict(zip(fixed, coords)), free, seeds)
        points.append(dict(point, coordinates=list(coords)))
    reference = baseline['chi2']
    # Large common offsets must not hide a material improvement in chi-square.
    inconsistent = any(reference - pt['chi2'] > 1e-12 for pt in points)
    valid = baseline['resolved'] and not inconsistent
    for pt in points:
        delta = max(0., pt['chi2'] - reference) if valid and pt['resolved'] else None
        pt.update(delta_chi2=delta, inside=None if delta is None else delta <= cutoff)
    return {'parameters': p['names'], 'lower': p['lower'], 'upper': p['upper'],
            'axis_order': [p['names'][i] for i in fixed],
            'baseline': baseline, 'baseline_valid': valid, 'better_conditional_fit': inconsistent,
            'sampled_components': components(points) if len(fixed) == 1 else None,
            'cutoff': cutoff, 'points': points, 'unresolved_count': sum(not pt['resolved'] for pt in points)}


def preview(problem, request):
    frozen, p = task.snapshot(problem)
    require(isinstance(request, dict) and set(request) == {
        'schema', 'axes', 'starts', 'cutoff', 'max_model_callbacks'} and request['schema'] == REQUEST,
        'invalid profile request')
    *_, calls = layout(p, request['axes'], request['starts'], request['cutoff'])
    bound = calls * sum(e['role'] == 'train' for e in p['experiments'])
    cap = request['max_model_callbacks']
    require(type(cap) is int and bound <= cap <= 1000000, 'profile callback budget exceeded')
    body = {'schema': 'eonopt.profile-plan.v1', 'inverse': frozen, 'request': request,
            'implementation_sha256': task.sha(__file__), 'callback_upper_bound': bound}
    return task.seal(body, 'plan_sha256'), p


def evaluate(root, plan, p, replay):
    train = [e for e in p['experiments'] if e['role'] == 'train']
    cache = root/'evaluations'
    calls = 0
    receipts = {}

    def residual(x):
        nonlocal calls
        values = []
        for e in train:
            calls += 1
            require(calls <= plan['callback_upper_bound'], 'callback bound exceeded')
            req, _ = runner.request(e['spec'], x)
            static = dict(req)
            del static['parameters']
            require(runner.digest(runner.canonical(static)) ==
                    plan['inverse']['identity']['runtime_material'][e['name']], 'profile runtime drift')
            key = runner.digest(runner.canonical(req))
            if not replay:
                require(runner.run(e['spec'], x, cache)['key'] == key, 'profile request changed')
            folder = cache/key
            rec = task.read(folder/'success.json')
            require(rec['status'] == 'success' and rec['key'] == key and
                    re.fullmatch(r'attempt-[0-9a-f]{32}', rec['attempt']), 'invalid profile receipt')
            attempt = folder/rec['attempt']
            raw = attempt/'responses.json'
            require(runner.canonical(task.read(attempt/'request.json')) == runner.canonical(req) and
                    task.sha(raw) == rec['response_sha256'], 'profile evidence mismatch')
            predicted = runner.numeric(task.read(raw)['responses'], len(e['observed']))
            require(predicted == rec['responses'], 'profile response mismatch')
            receipts[key] = rec['response_sha256']
            values.extend((v-y)/s for v, y, s in zip(predicted, e['observed'], e['sigma']))
        return values

    req = plan['request']
    result = analyze(p, req['axes'], req['starts'], req['cutoff'], residual)
    require(preview(p['path'], req)[0] == plan, 'profile inputs changed')
    require(task.canonical(task.read(root/'plan.json')) == task.canonical(plan),
            'profile plan changed during evaluation')
    body = {'schema': SCHEMA, 'qualification': 'bounded_multistart_data_only_grid',
            'source': {'plan_sha256': plan['plan_sha256'], 'receipts_sha256': task.digest(receipts)},
            'model_callbacks': calls, 'unique_requests': len(receipts), **result,
            'scope': 'Independent Gaussian observation errors with supplied sigma. Training only. '
                     'User cutoff on sampled points. Local fits do not certify global optima or coverage.'}
    return task.seal(body, 'view_sha256')


def execute(problem, request, root, expected):
    plan, p = preview(problem, request)
    require(expected == plan['plan_sha256'], 'profile approval mismatch')
    root = Path(root)
    root.mkdir(exist_ok=False)
    with task.controller(root):
        task.write(root/'plan.json', plan)
        result = evaluate(root, plan, p, False)
        task.write(root/'profile.json', result)
        return result


def build(root):
    root = Path(root).resolve(strict=True)
    with task.controller(root):
        plan = task.verify(task.read(root/'plan.json'), 'plan_sha256')
        fresh, p = preview(plan['inverse']['problem_path'], plan['request'])
        require(task.canonical(plan) == task.canonical(fresh), 'profile plan changed')
        stored = task.read(root/'profile.json')
        result = evaluate(root, plan, p, True)
        require(task.canonical(result) == task.canonical(stored), 'profile replay mismatch')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preview', 'run', 'verify'])
    parser.add_argument('--problem', type=Path)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--expected-plan-sha256')
    args = parser.parse_args()
    try:
        if args.action == 'verify':
            require(args.root and not (args.problem or args.request or args.expected_plan_sha256),
                    'verify takes only --root')
            result = build(args.root)
        else:
            require(args.problem and args.request, 'problem and request required')
            request = task.read(args.request)
            if args.action == 'preview':
                require(not (args.root or args.expected_plan_sha256), 'unexpected preview options')
                result = preview(args.problem, request)[0]
            else:
                require(args.root and args.expected_plan_sha256, 'new root and approval required')
                result = execute(args.problem, request, args.root, args.expected_plan_sha256)
        print(task.canonical(result).decode('ascii'))
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
