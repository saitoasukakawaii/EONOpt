"""Explicit, restartable batches for an approved profile-likelihood grid."""
import argparse
import itertools
from pathlib import Path

import profile_likelihood as profile
import inverse_task as task
import eonopt_run as runner

require = task.require


def units(p, request):
    fixed, free, grids, starts, seeds, _ = profile.layout(
        p, request['axes'], request['starts'], request['cutoff'])
    yield {}, list(range(len(p['names']))), starts
    for coords in itertools.product(*grids):
        yield dict(zip(fixed, coords)), free, seeds


def prepare(problem, request, root, approval):
    plan, p = profile.preview(problem, request)
    require(plan['plan_sha256'] == approval, 'profile approval mismatch')
    root = Path(root)
    root.mkdir(exist_ok=False)
    with task.controller(root):
        (root/'parts').mkdir()
        task.write(root/'plan.json', plan)
        task.write(root/'batch.json', {'plan_sha256': approval, 'controller_sha256': task.sha(__file__)})
        return snapshot(root, plan, p)[0]


def load(root):
    plan = task.verify(task.read(root/'plan.json'), 'plan_sha256')
    frozen = task.read(root/'batch.json')
    require(frozen == {'plan_sha256': plan['plan_sha256'], 'controller_sha256': task.sha(__file__)},
            'batch controller or plan changed')
    fresh, p = profile.preview(plan['inverse']['problem_path'], plan['request'])
    require(task.canonical(plan) == task.canonical(fresh), 'profile inputs changed')
    return plan, p


def snapshot(root, plan, p):
    work = list(units(p, plan['request']))
    total = len(work)
    ntrain = sum(e['role'] == 'train' for e in p['experiments'])
    parts = []
    paths = sorted((root/'parts').glob('*.json'))
    require(len(paths) <= total, 'unexpected profile checkpoint')
    for index, path in enumerate(paths):
        require(path.name == f'{index:05d}.json', 'noncontiguous profile checkpoints')
        part = task.verify(task.read(path), 'part_sha256')
        require(part['plan_sha256'] == plan['plan_sha256'] and part['index'] == index,
                'profile checkpoint identity mismatch')
        trials = part['fit']['trials']
        require(len(trials) == len(work[index][2]) and
                all(type(t['evaluations']) is int and 1 <= t['evaluations'] <= p['options']['budget']
                    for t in trials) and
                part['callbacks'] == ntrain * sum(t['evaluations'] for t in trials),
                'invalid profile checkpoint counts')
        parts.append(part)
    final = root/'profile.json'
    require(not final.exists() or len(parts) == total, 'missing completed checkpoint')
    phase = 'complete' if final.exists() else 'ready_to_verify' if len(parts) == total else 'pending'
    next_unit = None
    if len(parts) < total:
        fixed, free, starts = work[len(parts)]
        next_unit = {'kind': 'conditional' if fixed else 'baseline', 'starts': len(starts),
                     'fixed': {p['names'][i]: value for i, value in fixed.items()},
                     'callback_upper_bound': ntrain * len(starts) * (p['options']['budget'] if free else 1)}
    body = {'schema': 'eonopt.profile-batch-status.v1', 'next_unit': next_unit, 'plan_sha256': plan['plan_sha256'],
            'phase': phase, 'total_units': total, 'completed_units': len(parts),
            'completed_callbacks': sum(x['callbacks'] for x in parts),
            'callback_upper_bound': plan['callback_upper_bound'],
            'parts_sha256': task.digest([x['part_sha256'] for x in parts]),
            'result_sha256': task.sha(final) if final.exists() else None}
    return task.seal(body, 'status_sha256'), parts


def status(root):
    root = Path(root).resolve(strict=True)
    with task.controller(root):
        return snapshot(root, *load(root))[0]


def run_unit(root, plan, p, index, unit, used):
    cache = root/'evaluations'
    calls = 0

    def residual(x):
        nonlocal calls
        values = []
        for e in p['experiments']:
            if e['role'] != 'train':
                continue
            calls += 1
            require(used + calls <= plan['callback_upper_bound'], 'profile budget exceeded')
            req, _ = runner.request(e['spec'], x)
            static = dict(req)
            del static['parameters']
            require(runner.digest(runner.canonical(static)) ==
                    plan['inverse']['identity']['runtime_material'][e['name']], 'profile runtime drift')
            key = runner.digest(runner.canonical(req))
            folder = cache/key
            require((folder/'success.json').is_file() or not any(folder.glob('attempt-*')),
                    'unfinished or failed model attempt; inspect before recovery')
            rec = runner.run(e['spec'], x, cache)
            require(rec['key'] == key, 'profile request changed')
            predicted = runner.numeric(rec['responses'], len(e['observed']))
            values.extend((v-y)/s for v, y, s in zip(predicted, e['observed'], e['sigma']))
        return values

    result = profile.fit(p, residual, *unit)
    part = task.seal({'plan_sha256': plan['plan_sha256'], 'index': index,
                      'callbacks': calls, 'fit': result}, 'part_sha256')
    task.write(root/'parts'/f'{index:05d}.json', part)
    return calls


def advance(root, expected, count):
    require(type(count) is int and 1 <= count <= 4097, 'invalid unit count')
    root = Path(root).resolve(strict=True)
    with task.controller(root):
        plan, p = load(root)
        before, parts = snapshot(root, plan, p)
        require(expected == before['status_sha256'], 'stale profile batch status')
        require(before['phase'] != 'complete', 'profile already complete')
        used = before['completed_callbacks']
        work = itertools.islice(units(p, plan['request']), len(parts), len(parts)+count)
        for index, unit in enumerate(work, len(parts)):
            used += run_unit(root, plan, p, index, unit, used)
        after, parts = snapshot(root, *load(root))
        if after['phase'] == 'ready_to_verify':
            result = profile.evaluate(root, plan, p, True)
            require(used == result['model_callbacks'], 'profile replay callback mismatch')
            for part, fit in zip(parts, [result['baseline'], *result['points']]):
                require(task.canonical(part['fit']) == task.canonical({k: fit[k] for k in
                        ('trials', 'best_index', 'chi2', 'resolved')}), 'profile checkpoint replay mismatch')
            task.write(root/'profile.json', result)
            after, _ = snapshot(root, plan, p)
        return after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    start = sub.add_parser('prepare')
    start.add_argument('--problem', type=Path, required=True)
    start.add_argument('--request', type=Path, required=True)
    start.add_argument('--expected-plan-sha256', required=True)
    step = sub.add_parser('advance')
    step.add_argument('--expected-status-sha256', required=True)
    step.add_argument('--units', type=int, required=True)
    for cmd in (start, step, sub.add_parser('status')):
        cmd.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            result = prepare(args.problem, task.read(args.request), args.root, args.expected_plan_sha256)
        elif args.command == 'advance':
            result = advance(args.root, args.expected_status_sha256, args.units)
        else:
            result = status(args.root)
        print(task.canonical(result).decode('ascii'))
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
