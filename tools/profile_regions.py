"""Extract sampled profile regions and refine one-dimensional crossings."""
import argparse
import itertools
import math
from pathlib import Path
import re

import eonopt_run as runner
import inverse_task as task
import profile_likelihood as profile

SCHEMA = 'eonopt.profile-regions.v1'
require = task.require


def brackets(points):
    for a, b in zip(points, points[1:]):
        if a['inside'] is not None and b['inside'] is not None and a['inside'] != b['inside']:
            yield a, b


def refine(base, tolerance, rounds, solve):
    """Bisect observed sign changes. Do not invent crossings across missing fits."""
    points = list(base['points'])
    reference = base['baseline']['chi2']
    cutoff = base['cutoff']
    steps = []
    for _ in range(rounds):
        added = []
        for a, b in brackets(points):
            lo, hi = a['coordinates'][0], b['coordinates'][0]
            x = lo + (hi-lo)/2
            if hi-lo <= tolerance or not lo < x < hi:
                continue
            result = solve(x)
            require(reference-result['chi2'] <= 1e-12,
                    'conditional fit improves baseline; repeat baseline search')
            delta = max(0., result['chi2']-reference) if result['resolved'] else None
            point = dict(result, coordinates=[x], delta_chi2=delta,
                         inside=None if delta is None else delta <= cutoff)
            added.append(point)
        if not added:
            break
        steps.append([p['coordinates'][0] for p in added])
        points = sorted(points+added, key=lambda p: p['coordinates'][0])
    crossings = []
    for a, b in brackets(points):
        lo, hi = a['coordinates'][0], b['coordinates'][0]
        width = hi-lo
        status = 'tolerance' if width <= tolerance else (
            'round_limit' if lo < lo+width/2 < hi else 'precision_limit')
        crossings.append(dict(lower=lo, upper=hi, lower_inside=a['inside'], width=width, status=status))
    return {'points': points, 'rounds': steps, 'brackets': crossings,
            'components': profile.components(points),
            'unresolved': [p['coordinates'] for p in points if p['inside'] is None]}


def joint(base):
    """Four-neighbor sampled components and unambiguous marching-squares segments."""
    points = {tuple(p['coordinates']): p for p in base['points']}
    xs, ys = [sorted({xy[i] for xy in points}) for i in (0, 1)]
    require(len(points) == len(xs)*len(ys) == len(base['points']), 'incomplete joint grid')
    mask = [[points[x,y]['inside'] for y in ys] for x in xs]
    seen = set()
    groups = []
    for i, j in itertools.product(range(len(xs)), range(len(ys))):
        if not mask[i][j] or (i,j) in seen:
            continue
        stack, members = [(i,j)], []
        edge = False
        while stack:
            u, v = stack.pop()
            if (u,v) in seen:
                continue
            seen.add((u,v))
            members.append([u,v])
            for a, b in ((u-1,v),(u+1,v),(u,v-1),(u,v+1)):
                if not (0 <= a < len(xs) and 0 <= b < len(ys)):
                    edge = True
                elif mask[a][b] and (a,b) not in seen:
                    stack.append((a,b))
        groups.append(dict(indices=sorted(members), touches_grid_edge=edge))
    segments, gaps, ambiguous = [], [], []
    edges = set()
    for i, j in itertools.product(range(len(xs)-1), range(len(ys)-1)):
        cell = [points[xs[a],ys[b]] for a,b in ((i,j),(i+1,j),(i+1,j+1),(i,j+1))]
        if any(p['inside'] is None for p in cell):
            gaps.append([i,j])
            continue
        cuts = []
        for a, b in zip(cell, cell[1:]+cell[:1]):
            if a['inside'] == b['inside']:
                continue
            # Interpolate a shared edge in the same direction from either cell.
            if a['coordinates'] > b['coordinates']:
                a, b = b, a
            d = a['delta_chi2']
            t = (base['cutoff']-d)/(b['delta_chi2']-d)
            cuts.append(b['coordinates'] if t == 1 else
                        [x+t*(y-x) for x,y in zip(a['coordinates'], b['coordinates'])])
        if len(cuts) == 4:
            ambiguous.append([i,j])
        elif len(cuts) == 2 and cuts[0] != cuts[1]:
            edge = tuple(sorted(map(tuple, cuts)))
            if edge not in edges:
                segments.append(cuts)
                edges.add(edge)
    return dict(axes=[xs,ys], inside=mask, components=groups, segments=segments,
                incomplete_cells=gaps, ambiguous_cells=ambiguous)


def envelope(base, region, **extra):
    body = {'schema': SCHEMA, 'qualification': 'sampled_profile_geometry',
            'source_view_sha256': base['view_sha256'], 'axis_order': base['axis_order'],
            'cutoff': base['cutoff'], 'region': region, **extra,
            'scope': 'Observed crossings only. Joint segments use linear edge interpolation. '
                     'No guarantee of coverage, global optimality or unseen components.'}
    return task.seal(body, 'view_sha256')


def preview(parent, tolerance, rounds, cap):
    parent = Path(parent).resolve(strict=True)
    base = profile.build(parent)
    require(len(base['axis_order']) == 1 and base['baseline_valid'], 'valid one-axis baseline required')
    require(type(tolerance) in (int, float) and math.isfinite(tolerance) and tolerance > 0 and
            type(rounds) is int and 1 <= rounds <= 52, 'invalid refinement controls')
    plan = task.verify(task.read(parent/'plan.json'), 'plan_sha256')
    require(plan['plan_sha256'] == base['source']['plan_sha256'], 'parent plan changed')
    req = plan['request']
    fresh, p = profile.preview(plan['inverse']['problem_path'], req)
    require(fresh == plan, 'parent runtime changed')
    fixed, free, _, _, seeds, _ = profile.layout(p, req['axes'], req['starts'], req['cutoff'])
    count = 0
    for a, b in brackets(base['points']):
        width = b['coordinates'][0]-a['coordinates'][0]
        if width > tolerance:
            count += rounds
    require(0 < count * len(seeds) <= 4096, 'no refinable brackets or too many fits')
    bound = count * len(seeds) * (p['options']['budget'] if free else 1) * sum(
        e['role'] == 'train' for e in p['experiments'])
    require(type(cap) is int and bound <= cap <= 1000000, 'refinement budget exceeded')
    body = dict(schema='eonopt.profile-refinement.v1', parent=str(parent),
                source_view_sha256=base['view_sha256'], tolerance=tolerance,
                rounds=rounds, max_model_callbacks=cap, callback_upper_bound=bound,
                implementation_sha256=task.sha(__file__))
    return task.seal(body, 'plan_sha256'), (base, plan, p, fixed[0], free, seeds)


def evaluate(root, spec, context, replay):
    base, plan, p, index, free, seeds = context
    receipts = {}
    calls = 0
    parent = Path(spec['parent'])

    def residual(x):
        nonlocal calls
        values = []
        for e in p['experiments']:
            if e['role'] != 'train':
                continue
            calls += 1
            require(calls <= spec['callback_upper_bound'], 'refinement callback bound exceeded')
            req, _ = runner.request(e['spec'], x)
            static = dict(req)
            del static['parameters']
            require(runner.digest(runner.canonical(static)) ==
                    plan['inverse']['identity']['runtime_material'][e['name']], 'runtime drift')
            key = runner.digest(runner.canonical(req))
            folder = parent/'evaluations'/key
            if not (folder/'success.json').is_file():
                folder = root/'evaluations'/key
                if not replay:
                    require(runner.run(e['spec'], x, folder.parent)['key'] == key, 'request changed')
            rec = task.read(folder/'success.json')
            require(rec['status'] == 'success' and rec['key'] == key and
                    re.fullmatch(r'attempt-[0-9a-f]{32}', rec['attempt']), 'bad refinement receipt')
            attempt = folder/rec['attempt']
            raw = attempt/'responses.json'
            require(runner.canonical(task.read(attempt/'request.json')) == runner.canonical(req)
                    and task.sha(raw) == rec['response_sha256'], 'refinement evidence mismatch')
            predicted = runner.numeric(task.read(raw)['responses'], len(e['observed']))
            require(predicted == rec['responses'], 'refinement response mismatch')
            receipts[key] = rec['response_sha256']
            values.extend((v-y)/s for v,y,s in zip(predicted, e['observed'], e['sigma']))
        return values

    def solve(x):
        return profile.fit(p, residual, {index:x}, free, seeds)

    result = refine(base, spec['tolerance'], spec['rounds'], solve)
    require(task.canonical(task.read(parent/'profile.json')) == task.canonical(base) and
            task.canonical(task.read(parent/'plan.json')) == task.canonical(plan) and
            profile.preview(p['path'], plan['request'])[0] == plan and
            task.read(root/'refinement.json') == spec, 'refinement inputs changed')
    return envelope(base, result, refinement=spec, model_callbacks=calls,
                    receipts_sha256=task.digest(receipts))


def execute(parent, root, tolerance, rounds, cap, expected):
    spec, context = preview(parent, tolerance, rounds, cap)
    require(spec['plan_sha256'] == expected, 'refinement approval mismatch')
    root = Path(root).resolve()
    require(Path(spec['parent']) not in root.parents, 'separate refinement directory required')
    root.mkdir(exist_ok=False)
    with task.controller(root):
        task.write(root/'refinement.json', spec)
        result = evaluate(root, spec, context, False)
        task.write(root/'regions.json', result)
        return result


def build(root):
    root = Path(root).resolve(strict=True)
    if not (root/'refinement.json').exists():
        base = profile.build(root)
        require(base['baseline_valid'], 'unreliable profile baseline')
        region = joint(base) if len(base['axis_order']) == 2 else refine(base, 0., 0, None)
        return envelope(base, region)
    with task.controller(root):
        spec = task.verify(task.read(root/'refinement.json'), 'plan_sha256')
        fresh, context = preview(spec['parent'], spec['tolerance'], spec['rounds'], spec['max_model_callbacks'])
        require(task.canonical(spec) == task.canonical(fresh), 'refinement source changed')
        result = evaluate(root, spec, context, True)
        require(task.canonical(task.read(root/'regions.json')) == task.canonical(result),
                'region replay mismatch')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    run = commands.add_parser('run')
    run.add_argument('--root', type=Path, required=True)
    run.add_argument('--expected-plan-sha256', required=True)
    for cmd in (commands.add_parser('preview'), run):
        cmd.add_argument('--parent', type=Path, required=True)
        cmd.add_argument('--tolerance', type=float, required=True)
        cmd.add_argument('--rounds', type=int, required=True)
        cmd.add_argument('--max-model-callbacks', type=int, required=True)
    args = parser.parse_args()
    try:
        controls = args.tolerance, args.rounds, args.max_model_callbacks
        if args.action == 'preview':
            result = preview(args.parent, *controls)[0]
        else:
            result = execute(args.parent, args.root, *controls, args.expected_plan_sha256)
        print(task.canonical(result).decode('ascii'))
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
