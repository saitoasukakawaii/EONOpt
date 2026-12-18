"""Checkpointed, round-by-round Slurm arrays for an approved multilevel refinement."""
import argparse
import itertools
import os
from pathlib import Path
import re
import shlex
import sys

import eonopt_run as runner
import inverse_task as task
import profile_array as array
import profile_likelihood as profile
import profile_multilevel as multi
import profile_regions as regions
import profile_stability as stability

require = task.require


def _preview(spec):
    require(spec['schema'] == multi.SCHEMA, 'multilevel refinement plan required')
    fresh, context = regions.preview(spec['parent'], spec['tolerance'], spec['rounds'],
                                     spec['max_model_callbacks'], cutoffs=spec['cutoffs'],
                                     stable_shift=spec.get('stable_shift'))
    require(task.canonical(spec) == task.canonical(fresh), 'refinement plan changed')
    return context


def _identity(spec, plan, p):
    training = [e for e in p['experiments'] if e['role'] == 'train']
    require(all(not e['spec'].get('launcher') for e in training),
            'refinement arrays require single-process training models')
    require(task.sha(regions.__file__) == spec['implementation_sha256'] and
            task.sha(multi.__file__) == spec['multilevel_sha256'], 'refinement code changed')
    if 'stable_shift' in spec:
        require(task.sha(stability.__file__) == spec['stability_sha256'], 'stability code changed')
    return dict(plan_sha256=spec['plan_sha256'], parent_plan_sha256=plan['plan_sha256'],
                controller_sha256=task.sha(__file__), helper_sha256=task.sha(array.__file__),
                threads=max(e['spec'].get('threads', 1) for e in training))


def _stable(spec, samples, parts):
    """Recover the two latest passes from ordered checkpoints, including after restart."""
    batches = itertools.groupby(reversed(parts), key=lambda p: p['array_sha256'])
    for _ in range(2):
        group = next(batches, None)
        if group is None:
            return False
        before = samples.copy()
        for part in group[1]:
            del before[tuple(part['coordinates'])]
        count = len(samples)-len(before)
        _, step = multi.propose(before, spec['widths'], spec['cutoffs'], count)
        require(step['new_points'] == count, 'inconsistent refinement round size')
        if not stability.assess(before, samples, spec, step)['stable']:
            return False
        samples = before
    return True


def _manifest(spec, context, number, parts):
    base, plan, p = context[:3]
    samples = {tuple(pt['coordinates']): pt for pt in base['points']}
    for part in parts:
        fit = part['fit']
        diff = fit['chi2'] - base['baseline']['chi2']
        require(diff >= -1e-12, 'conditional fit improves baseline; repeat baseline search')
        samples[tuple(part['coordinates'])] = dict(delta_chi2=max(0., diff) if fit['resolved'] else None)
    require(len(samples) == len(base['points']) + len(parts), 'duplicate refinement point')
    axes, step = multi.propose(samples, spec['widths'], spec['cutoffs'], spec['point_limit']-len(parts))
    if not step['new_points'] or number > spec['rounds']:
        return None
    if 'stable_shift' in spec and number >= 3 and _stable(spec, samples, parts):
        return None
    coords = [list(xy) for xy in itertools.product(*axes) if xy not in samples]
    require(len(coords) == step['new_points'], 'round cost mismatch')
    body = dict(schema='eonopt.refinement-array.v1', identity=_identity(spec, plan, p),
                round=number, offset=len(parts), coordinates=coords,
                previous_sha256=task.digest([v['part_sha256'] for v in parts]))
    return task.seal(body, 'array_sha256')


def prepare(spec, root, expected):
    require(task.verify(spec, 'plan_sha256')['plan_sha256'] == expected, 'refinement approval mismatch')
    context = _preview(spec)
    meta = _manifest(spec, context, 1, [])
    require(meta is not None, 'no initial round')
    root = Path(root).resolve()
    require(Path(spec['parent']) not in root.parents, 'separate refinement directory required')
    root.mkdir(exist_ok=False)
    with task.controller(root):
        for folder in ('parts', 'slots', 'claims'):
            (root/folder).mkdir()
        task.write(root/'refinement.json', spec)
        task.write(root/'array.json', meta)
        return _snapshot(root, spec, meta)[0]


def _load(root):
    meta = task.verify(task.read(root/'array.json'), 'array_sha256')
    spec = task.verify(task.read(root/'refinement.json'), 'plan_sha256')
    parent = Path(spec['parent'])
    plan = task.verify(task.read(parent/'plan.json'), 'plan_sha256')
    fresh, p = profile.preview(plan['inverse']['problem_path'], plan['request'])
    require(task.canonical(fresh) == task.canonical(plan), 'parent inputs changed')
    require(meta['identity'] == _identity(spec, plan, p), 'array identity changed')
    require(1 <= meta['round'] <= spec['rounds'] and 0 <= meta['offset'] <
            meta['offset']+len(meta['coordinates']) <= spec['point_limit'], 'invalid round size')
    return spec, meta, plan, p


def _part(root, spec, meta, index):
    part = task.verify(task.read(array.part_path(root, index)), 'part_sha256')
    require(part['index'] == index and type(part['callbacks']) is int and
            set(part['fit']) == {'trials', 'best_index', 'chi2', 'resolved'} and
            0 < part['callbacks'] <= spec['callbacks_per_point'], 'invalid point checkpoint')
    if index >= meta['offset']:
        require(part['array_sha256'] == meta['array_sha256'] and
                part['coordinates'] == meta['coordinates'][index-meta['offset']],
                'point checkpoint identity mismatch')
    return part


def _snapshot(root, spec, meta):
    offset = meta['offset']
    parts = [_part(root, spec, meta, i) for i in range(offset)]
    require(task.digest([v['part_sha256'] for v in parts]) == meta['previous_sha256'],
            'previous round checkpoints changed')
    pending, locked = [], []
    for slot in range(len(meta['coordinates'])):
        index = offset + slot
        if (root/'slots'/str(index)/'task.lock').exists():
            locked.append(slot)
        elif array.part_path(root, index).exists():
            parts.append(_part(root, spec, meta, index))
        else:
            pending.append(slot)
    published = (root/'regions.json').exists()
    require(not published or not pending, 'published refinement missing checkpoints')
    body = dict(schema='eonopt.refinement-array-status.v1', array=meta, published=published,
                completed=len(parts), completed_callbacks=sum(v['callbacks'] for v in parts),
                callback_upper_bound=spec['callback_upper_bound'], pending=pending, locked=locked,
                parts_sha256=task.digest([v['part_sha256'] for v in parts]))
    return task.seal(body, 'status_sha256'), parts


def status(root):
    with task.controller(root):
        spec, meta, plan, p = _load(root)
        base = task.verify(task.read(Path(spec['parent'])/'profile.json'), 'view_sha256')
        require(base['view_sha256'] == spec['source_view_sha256'], 'parent profile changed')
        state, parts = _snapshot(root, spec, meta)
        require(meta == _manifest(spec, (base, plan, p), meta['round'], parts[:meta['offset']]),
                'round manifest mismatch')
        return state


def _response(root, spec, experiment, x, req, key, replay):
    parent = Path(spec['parent'])/'evaluations'/key
    folder = parent if (parent/'success.json').is_file() else root/'evaluations'/key
    if not replay and not (folder/'success.json').is_file():
        require(not any(parent.glob('attempt-*')), 'unresolved parent attempt')
        with array.claim(root, key, req['timeout_seconds'] + 5):
            if not (folder/'success.json').is_file():
                require(not any(folder.glob('attempt-*')), 'unresolved attempt; inspect before recovery')
                require(runner.run(experiment['spec'], x, root/'evaluations')['key'] == key,
                        'model request changed')
    receipt = task.read(folder/'success.json')
    require(receipt['status'] == 'success' and receipt['key'] == key and
            re.fullmatch(r'attempt-[0-9a-f]{32}', receipt['attempt']), 'invalid point receipt')
    attempt = folder/receipt['attempt']
    raw = attempt/'responses.json'
    require(task.canonical(task.read(attempt/'request.json')) == task.canonical(req) and
            task.sha(raw) == receipt['response_sha256'], 'point evidence mismatch')
    values = runner.numeric(task.read(raw)['responses'], len(experiment['observed']))
    require(values == receipt['responses'], 'point response mismatch')
    return values


def _fit(root, spec, meta, plan, p, slot, replay):
    req = plan['request']
    fixed, free, _, _, seeds, _ = profile.layout(p, req['axes'], req['starts'], req['cutoff'])
    xy = meta['coordinates'][slot]
    calls = 0

    def residual(x):
        nonlocal calls
        values = []
        for e in p['experiments']:
            if e['role'] != 'train':
                continue
            calls += 1
            require(calls <= spec['callbacks_per_point'], 'point callback bound exceeded')
            request, _ = runner.request(e['spec'], x)
            static = dict(request)
            del static['parameters']
            require(runner.digest(runner.canonical(static)) ==
                    plan['inverse']['identity']['runtime_material'][e['name']], 'runtime drift')
            key = runner.digest(runner.canonical(request))
            y = _response(root, spec, e, x, request, key, replay)
            values.extend((v-a)/s for v,a,s in zip(y, e['observed'], e['sigma']))
        return values

    fit = profile.fit(p, residual, dict(zip(fixed, xy)), free, seeds)
    return task.seal(dict(index=meta['offset']+slot, array_sha256=meta['array_sha256'],
                          coordinates=xy, callbacks=calls, fit=fit), 'part_sha256')


def worker(root, slot, expected):
    spec, meta, plan, p = _load(root)
    require(meta['array_sha256'] == expected, 'stale refinement array')
    require(type(slot) is int and 0 <= slot < len(meta['coordinates']), 'invalid slot')
    index = meta['offset']+slot
    directory = root/'slots'/str(index)
    directory.mkdir(exist_ok=True)
    with task.controller(directory):
        path = array.part_path(root, index)
        if path.exists():
            return _part(root, spec, meta, index)
        require(not (root/'regions.json').exists(), 'refinement already published')
        require(task.read(root/'array.json') == meta, 'stale refinement array')
        part = _fit(root, spec, meta, plan, p, slot, False)
        require(_load(root)[1] == meta, 'array changed during execution')
        task.write(path, part)
        return part


def advance(root, expected):
    """Replay completed fits before opening the next round or publishing regions."""
    with task.controller(root):
        spec, meta, plan, p = _load(root)
        before, parts = _snapshot(root, spec, meta)
        require(before['status_sha256'] == expected, 'stale refinement status')
        require(not before['pending'] and not before['locked'], 'incomplete refinement round')
        context = _preview(spec)
        current = _manifest(spec, context, meta['round'], parts[:meta['offset']])
        require(current == meta, 'round manifest mismatch')
        for slot, part in enumerate(parts[meta['offset']:]):
            replay = _fit(root, spec, meta, plan, p, slot, True)
            require(task.canonical(replay) == task.canonical(part), 'point replay mismatch')
        following = _manifest(spec, context, meta['round']+1, parts)
        if following is None:
            result = regions.evaluate(root, spec, context, True)
            region = result['region']
            points = region.get('added_points', region.get('points'))
            by_xy = {tuple(pt['coordinates']): pt for pt in points}
            require(region['new_points'] == len(parts) and
                    result['model_callbacks'] == before['completed_callbacks'], 'final cost mismatch')
            for part in parts:
                point = by_xy[tuple(part['coordinates'])]
                require(task.canonical({k: point[k] for k in part['fit']}) == task.canonical(part['fit']),
                        'final fit mismatch')
        require(_load(root)[1] == meta and before == _snapshot(root, spec, meta)[0],
                'array changed during replay')
        if following is not None:
            require(not before['published'], 'unexpected early publication')
            task.write(root/'array.json', following)
            return _snapshot(root, spec, following)[0]
        if before['published']:
            require(task.canonical(task.read(root/'regions.json')) == task.canonical(result),
                    'published refinement differs from replay')
        else:
            task.write(root/'regions.json', result)
        return _snapshot(root, spec, meta)[0]


def _dispatchable(root, expected):
    state = status(root)
    require(state['status_sha256'] == expected, 'stale refinement status')
    require(state['pending'] and not state['locked'] and not state['published'], 'no dispatchable array')
    return state


def local(root, expected, points):
    state = _dispatchable(root, expected)
    require(type(points) is int and points > 0, 'invalid point limit')
    for slot in state['pending'][:points]:
        worker(root, slot, state['array']['array_sha256'])
    return status(root)


def script(root, expected, workers):
    state = _dispatchable(root, expected)
    indices = state['pending']
    require(type(workers) is int and 1 <= workers <= len(indices), 'invalid worker limit')
    meta = state['array']
    cmd = [sys.executable, str(Path(__file__).resolve()), 'worker', '--root', str(root.resolve()),
           '--expected-array-sha256', meta['array_sha256']]
    require(all('\n' not in v and '\r' not in v for v in cmd), 'invalid script path')
    ranges = []
    for _, group in itertools.groupby(enumerate(indices), lambda pair: pair[1]-pair[0]):
        ids = [v for _, v in group]
        ranges.append(str(ids[0]) if len(ids) == 1 else f'{ids[0]}-{ids[-1]}')
    return (f"#!/bin/sh\n#SBATCH --array={','.join(ranges)}%{workers}\n#SBATCH --ntasks=1\n"
            f"#SBATCH --cpus-per-task={meta['identity']['threads']}\nset -eu\nexec {shlex.join(cmd)}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    start = sub.add_parser('prepare')
    start.add_argument('--plan', type=Path, required=True)
    start.add_argument('--expected-plan-sha256', required=True)
    submit = sub.add_parser('script')
    submit.add_argument('--workers', type=int, required=True)
    run = sub.add_parser('worker')
    run.add_argument('--expected-array-sha256', required=True)
    batch = sub.add_parser('local')
    batch.add_argument('--points', type=int, required=True)
    step = sub.add_parser('advance')
    for cmd in (submit, step, batch):
        cmd.add_argument('--expected-status-sha256', required=True)
    for cmd in (start, submit, run, step, batch, sub.add_parser('status')):
        cmd.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        if args.command == 'prepare':
            result = prepare(task.read(args.plan), root, args.expected_plan_sha256)
        elif args.command == 'script':
            sys.stdout.buffer.write(script(root, args.expected_status_sha256, args.workers).encode())
            return
        elif args.command == 'worker':
            result = worker(root, int(os.environ['SLURM_ARRAY_TASK_ID']), args.expected_array_sha256)
        elif args.command == 'advance':
            result = advance(root, args.expected_status_sha256)
        elif args.command == 'local':
            result = local(root, args.expected_status_sha256, args.points)
        else:
            result = status(root)
        print(task.canonical(result).decode('ascii'))
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
