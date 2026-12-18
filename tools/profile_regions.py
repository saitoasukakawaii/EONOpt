"""Extract sampled profile regions and refine one or more cutoffs."""
import argparse
import itertools
import math
from pathlib import Path
import re

import eonopt_run as runner
import inverse_task as task
import profile_likelihood as profile
import profile_multilevel as multi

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
    import profile_contours as contours
    return dict(axes=[xs,ys], inside=mask, components=groups, segments=segments,
                **contours.trace(segments),
                incomplete_cells=gaps, ambiguous_cells=ambiguous)


def envelope(base, region, **extra):
    body = {'schema': SCHEMA, 'qualification': 'sampled_profile_geometry',
            'source_view_sha256': base['view_sha256'], 'axis_order': base['axis_order'],
            'cutoff': base['cutoff'], 'region': region, **extra,
            'scope': 'Observed crossings only. Joint segments use linear edge interpolation. '
                     'No guarantee of coverage, global optimality or unseen components.'}
    return task.seal(body, 'view_sha256')


def sources(spec):
    """Original grid followed by immutable, ordered refinement directories."""
    return [Path(spec['parent'])] + [Path(s['root']) for s in spec.get('history', [])]


def inherited_receipt(spec, key):
    for source in reversed(sources(spec)):
        folder = source/'evaluations'/key
        if (folder/'success.json').is_file():
            return folder
        if folder.is_dir():
            require(not any(folder.glob('attempt-*')), 'unresolved parent attempt')
    return None


def combined_points(base, result):
    region = result['region']
    if len(base['axis_order']) == 1:
        return region['points']
    return base['points'] + region['added_points']


def _extend(base, root, result):
    points = combined_points(base, result)
    record = dict(root=str(root), view_sha256=result['view_sha256'],
                  new_points=len(points)-len(base['points']), model_callbacks=result['model_callbacks'])
    # Keep the original profile identity. The additional samples are bound by history.
    return dict(base, points=points), record


def read_grid(spec):
    """Load pinned samples for status and drift checks, without optimizer replay."""
    base = task.verify(task.read(Path(spec['parent'])/'profile.json'), 'view_sha256')
    require(base['view_sha256'] == spec['source_view_sha256'], 'parent profile changed')
    for entry in spec.get('history', []):
        root = Path(entry['root'])
        result = task.verify(task.read(root/'regions.json'), 'view_sha256')
        require(task.canonical(task.read(root/'refinement.json')) == task.canonical(result['refinement']),
                'prior refinement plan changed')
        base, actual = _extend(base, root, result)
        require(actual == entry, 'prior refinement changed')
    return base


def replay_grid(root):
    """Replay the original profile once, then each completed stage in order."""
    root = Path(root).resolve(strict=True)
    if not (root/'refinement.json').exists():
        return root, profile.build(root), [], None
    spec = task.verify(task.read(root/'refinement.json'), 'plan_sha256')
    origin, *previous = sources(spec)
    paths = [p.resolve(strict=True) for p in (origin, *previous, root)]
    require(len(set(paths)) == len(paths), 'repeated profile evidence directory')
    base = profile.build(origin)
    history = []
    for stage in paths[1:]:
        with task.controller(stage):
            result = _replay(stage, origin, base, history)
        base, entry = _extend(base, stage, result)
        history.append(entry)
    return origin, base, history, result


def preview(parent, tolerance, rounds, cap, *, cutoffs=None, stable_shift=None):
    if stable_shift is not None:
        require((cutoffs is not None or (Path(parent)/'refinement.json').is_file()) and
                type(stable_shift) in (float, int) and 0 < stable_shift <= 1,
                'stable shift requires cutoffs and a fraction in (0, 1]')
    origin, base, history, last = replay_grid(parent)
    if last and cutoffs is None:
        cutoffs = last['refinement'].get('cutoffs', [base['cutoff']])
    return _plan(origin, base, history, tolerance, rounds, cap, cutoffs, stable_shift)


def _plan(parent, base, history, tolerance, rounds, cap, cutoffs, stable_shift):
    if stable_shift is not None:
        require(cutoffs is not None and type(stable_shift) in (float, int) and 0 < stable_shift <= 1,
                'stable shift requires cutoffs and a fraction in (0, 1]')
    if cutoffs is not None:
        cutoffs = multi.validate_cutoffs(cutoffs)
    dim = len(base['axis_order'])
    require(dim in (1, 2) and base['baseline_valid'], 'valid profile baseline required')
    widths = [tolerance] if dim == 1 else tolerance
    require(isinstance(widths, list) and len(widths) == dim and
            all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in widths) and
            type(rounds) is int and 1 <= rounds <= 52, 'invalid refinement controls')
    plan = task.verify(task.read(parent/'plan.json'), 'plan_sha256')
    require(plan['plan_sha256'] == base['source']['plan_sha256'], 'parent plan changed')
    req = plan['request']
    fresh, p = profile.preview(plan['inverse']['problem_path'], req)
    require(fresh == plan, 'parent runtime changed')
    fixed, free, _, _, seeds, _ = profile.layout(p, req['axes'], req['starts'], req['cutoff'])
    if dim == 2 or cutoffs is not None:
        require(type(cap) is int and 0 < cap <= 1000000, 'invalid refinement budget')
        per_point = len(seeds) * (p['options']['budget'] if free else 1) * sum(
            e['role'] == 'train' for e in p['experiments'])
        limit = min(4096 // len(seeds), cap // per_point)
        points = {tuple(pt['coordinates']): pt for pt in base['points']}
        if cutoffs is not None:
            _, first = multi.propose(points, widths, cutoffs, limit)
            require(first['full_round_points'], 'no refinable crossings at requested cutoffs')
            require(first['new_points'], 'minimum refinement exceeds budget or fit limit: '
                    f"{first['minimum_new_points'] * per_point} callbacks required")
            # A one-round execution can reserve exactly its proposed fits. Keep
            # the real point cap for distinguishing a round stop from exhaustion.
            reserved = first['new_points'] if rounds == 1 else limit
            body = dict(schema=multi.SCHEMA, parent=str(parent), cutoffs=cutoffs, widths=widths,
                        source_view_sha256=base['view_sha256'], tolerance=tolerance, rounds=rounds,
                        max_model_callbacks=cap, callback_upper_bound=reserved*per_point,
                        first_round=first, callbacks_per_point=per_point, point_limit=limit,
                        axis_order=base['axis_order'], implementation_sha256=task.sha(__file__),
                        multilevel_sha256=task.sha(multi.__file__))
            if history:
                body.update(history=list(history), inherited_points=len(points),
                            prior_refinement_callbacks=sum(s['model_callbacks'] for s in history))
            if stable_shift is not None:
                import profile_stability as stability
                body.update(stable_shift=stable_shift, stability_sha256=task.sha(stability.__file__))
            if dim == 2:
                import profile_contours as contours
                body['contours_sha256'] = task.sha(contours.__file__)
            return task.seal(body, 'plan_sha256'), (base, plan, p, fixed, free, seeds)
        import profile_contours as contours
        _, count, _, _ = contours.propose(points, widths)
        require(count > 0, 'no refinable joint crossings')
        require(count <= limit, 'first joint round exceeds refinement budget or fit limit')
        body = dict(schema='eonopt.joint-refinement.v1', parent=str(parent),
                    source_view_sha256=base['view_sha256'], tolerance=widths, rounds=rounds,
                    max_model_callbacks=cap, callback_upper_bound=limit*per_point,
                    first_round_points=count, callbacks_per_point=per_point, point_limit=limit,
                    axis_order=base['axis_order'], implementation_sha256=task.sha(__file__),
                    contours_sha256=task.sha(contours.__file__))
        return task.seal(body, 'plan_sha256'), (base, plan, p, fixed, free, seeds)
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
            folder = inherited_receipt(spec, key)
            if folder is None:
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

    if spec['schema'] == multi.SCHEMA:
        def solve_point(xy):
            return profile.fit(p, residual, dict(zip(index, xy)), free, seeds)

        def geometry(grid):
            if len(index) == 2:
                return joint(grid)
            return refine(grid, spec['widths'][0], 0, None)

        result = multi.refine(base, spec, solve_point, geometry)
    elif len(base['axis_order']) == 2:
        import profile_contours as contours

        def solve_pair(xy):
            return profile.fit(p, residual, dict(zip(index, xy)), free, seeds)

        result = contours.refine(base, spec['tolerance'], spec['rounds'], spec['point_limit'],
                                 solve_pair, joint)
    else:
        def solve(x):
            return profile.fit(p, residual, {index:x}, free, seeds)

        result = refine(base, spec['tolerance'], spec['rounds'], solve)
    require(task.canonical(read_grid(spec)) == task.canonical(base) and
            task.canonical(task.read(parent/'plan.json')) == task.canonical(plan) and
            profile.preview(p['path'], plan['request'])[0] == plan and
            task.read(root/'refinement.json') == spec, 'refinement inputs changed')
    return envelope(base, result, refinement=spec, model_callbacks=calls,
                    receipts_sha256=task.digest(receipts))


def execute(parent, root, tolerance, rounds, cap, expected, *, cutoffs=None, stable_shift=None):
    spec, context = preview(parent, tolerance, rounds, cap, cutoffs=cutoffs, stable_shift=stable_shift)
    require(spec['plan_sha256'] == expected, 'refinement approval mismatch')
    root = Path(root).resolve()
    require(all(p not in root.parents for p in sources(spec)), 'separate refinement directory required')
    root.mkdir(exist_ok=False)
    with task.controller(root):
        task.write(root/'refinement.json', spec)
        result = evaluate(root, spec, context, False)
        task.write(root/'regions.json', result)
        return result


def build(root):
    _, base, _, result = replay_grid(root)
    if result is not None:
        return result
    require(base['baseline_valid'], 'unreliable profile baseline')
    region = joint(base) if len(base['axis_order']) == 2 else refine(base, 0., 0, None)
    return envelope(base, region)


def _replay(root, origin, base, history):
    spec = task.verify(task.read(root/'refinement.json'), 'plan_sha256')
    fresh, context = _plan(origin, base, history, spec['tolerance'], spec['rounds'],
                           spec['max_model_callbacks'], spec.get('cutoffs'), spec.get('stable_shift'))
    # Read-only replay of previous implementations (LF and CRLF).
    # Fresh executions always require the current implementation digest.
    legacy_one = spec['schema'] == 'eonopt.profile-refinement.v1' and spec['implementation_sha256'] in (
            'ab717d1a4f13369f0f38ecf9a9eb443b746559616244ed404f3746b2da208f3c',
            '462dc3d941da0892cb641fbd0742ce383a7853fb9657a21c6d57f458c4e34dcb')
    legacy_grid = spec['schema'] in ('eonopt.profile-refinement.v1', 'eonopt.joint-refinement.v1') and spec['implementation_sha256'] in (
            '451d60ff79dfd4c3d63487f1d93ae3ab64d06acf7f1f5780918ba09e823ad70b',
            '16bd2025f8f5fce8ecb164a5c073af7c69e60125794a8da043ead1bd06d9d372')
    legacy_multi = 'stable_shift' not in spec and spec['implementation_sha256'] in (
        '614ca222bea035147b36392eb951f4cd02c1f90592a2b5f3d123116a5e0627d9',
        '9d60555641101ee371afd690a41de66b48c396a1ae6d00439813e8631c9009fa')
    if legacy_multi and spec['schema'] == multi.SCHEMA:
        require(spec['multilevel_sha256'] in (
            '9c80c929d86326d592cb47e4cf66dd7446a7cab3679365a7d8665e1562ad63f0',
            '5eb9cdc2f45934da68f4816df718a7746d4188b4e2346a56e4ff7f2f81f9e5fc'),
            'refinement source changed')
        fresh['multilevel_sha256'] = spec['multilevel_sha256']
    legacy_stability = spec['implementation_sha256'] in (
        'be50fef86d60ff512744ac6fa7f30572ab457622e99a9292752322c6e26c4a97',
        '65efefc02b24172b42effe4145e3fafed15a69d62703ccb4a3256ce6b8642690')
    if not history and (legacy_one or legacy_grid or legacy_multi or legacy_stability):
        if fresh['schema'] == multi.SCHEMA and fresh['rounds'] == 1:
            fresh['point_limit'] = fresh['first_round']['new_points']
        fresh['implementation_sha256'] = spec['implementation_sha256']
        fresh.pop('plan_sha256')
        fresh = task.seal(fresh, 'plan_sha256')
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
        cmd.add_argument('--parent', type=Path, required=True,
                         help='completed profile or refinement directory to extend')
        cmd.add_argument('--tolerance', type=float, required=True)
        cmd.add_argument('--y-tolerance', type=float, help='second physical axis width for joint grids')
        cmd.add_argument('--rounds', type=int, required=True)
        cmd.add_argument('--cutoffs', type=float, nargs='+',
                         help='share a new sampling budget across increasing delta chi-square cutoffs')
        cmd.add_argument('--stable-shift', type=float,
                         help='stop after two stable full rounds, in fractions of sampled axis spans')
        cmd.add_argument('--max-model-callbacks', type=int, required=True)
    args = parser.parse_args()
    try:
        tolerance = args.tolerance if args.y_tolerance is None else [args.tolerance, args.y_tolerance]
        controls = tolerance, args.rounds, args.max_model_callbacks
        if args.action == 'preview':
            result = preview(args.parent, *controls, cutoffs=args.cutoffs, stable_shift=args.stable_shift)[0]
        else:
            result = execute(args.parent, args.root, *controls, args.expected_plan_sha256,
                             cutoffs=args.cutoffs, stable_shift=args.stable_shift)
        print(task.canonical(result).decode('ascii'))
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
