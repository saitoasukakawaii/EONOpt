"""Shared-filesystem Slurm array adapter for approved multi-start profiles."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import sys
import time

import eonopt_run as runner
import inverse_task as task
import profile_batches as batches
import profile_likelihood as profile

require = task.require


def layout(plan, p):
    training = [e for e in p['experiments'] if e['role'] == 'train']
    require(all(not e['spec'].get('launcher') for e in training),
            'profile arrays require single-process training models')
    slots = []
    for unit, (fixed, free, starts) in enumerate(batches.units(p, plan['request'])):
        limit = len(training) * (p['options']['budget'] if free else 1)
        for start, seed in enumerate(starts):
            slots.append(dict(unit=unit, start=start, fixed=list(fixed.items()),
                              free=free, seed=seed, limit=limit))
    require(sum(s['limit'] for s in slots) == plan['callback_upper_bound'], 'array budget mismatch')
    meta = task.seal({'schema': 'eonopt.profile-array.v1', 'plan_sha256': plan['plan_sha256'],
                      'controller_sha256': task.sha(__file__), 'batches_sha256': task.sha(batches.__file__),
                      'slots_sha256': task.digest(slots), 'count': len(slots),
                      'threads': max(e['spec'].get('threads', 1) for e in training)},
                     'array_sha256')
    return meta, slots


def prepare(problem, request, root, approval):
    plan, p = profile.preview(problem, request)
    require(plan['plan_sha256'] == approval, 'profile approval mismatch')
    meta, slots = layout(plan, p)
    root.mkdir(exist_ok=False)
    with task.controller(root):
        for name in ('parts', 'claims', 'slots'):
            (root/name).mkdir()
        task.write(root/'plan.json', plan)
        task.write(root/'array.json', meta)
        return snapshot(root, meta, slots)


def load(root):
    plan = task.verify(task.read(root/'plan.json'), 'plan_sha256')
    fresh, p = profile.preview(plan['inverse']['problem_path'], plan['request'])
    require(task.canonical(plan) == task.canonical(fresh), 'profile inputs changed')
    meta, slots = layout(plan, p)
    require(task.canonical(meta) == task.canonical(task.read(root/'array.json')),
            'profile array identity changed')
    return plan, p, meta, slots


def part_path(root, index):
    return root/'parts'/f'{index:05d}.json'


def read_part(root, meta, slot, index):
    value = task.verify(task.read(part_path(root, index)), 'part_sha256')
    require(value['array_sha256'] == meta['array_sha256'] and value['index'] == index and
            value['unit'] == slot['unit'] and value['start'] == slot['start'] and
            type(value['callbacks']) is int and 0 < value['callbacks'] <= slot['limit'],
            'invalid profile array checkpoint')
    return value


def snapshot(root, meta, slots):
    pending, locked, hashes = [], [], []
    used = 0
    for i, slot in enumerate(slots):
        if (root/'slots'/str(i)/'task.lock').exists():
            locked.append(i)
        elif part_path(root, i).exists():
            part = read_part(root, meta, slot, i)
            used += part['callbacks']
            hashes.append(part['part_sha256'])
        else:
            pending.append(i)
    published = (root/'profile.json').exists()
    require(not published or not pending, 'published profile missing checkpoints')
    body = {'schema': 'eonopt.profile-array-status.v1', 'array': meta, 'published': published,
            'completed': len(hashes), 'pending': pending, 'locked': locked,
            'completed_callbacks': used, 'parts_sha256': task.digest(hashes)}
    return task.seal(body, 'status_sha256')


def status(root):
    return snapshot(root, *load(root)[2:])


@contextmanager
def claim(root, key, wait):
    """Serialize identical requests only. Never remove another process's lock."""
    lock = root/'claims'/key
    deadline = time.monotonic() + wait
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RuntimeError('shared request busy; inspect before recovery') from None
            time.sleep(.1)
    try:
        yield
    finally:
        lock.rmdir()


def worker(root, index, expected):
    plan, p, meta, slots = load(root)
    require(meta['array_sha256'] == expected, 'stale profile array')
    require(type(index) is int and 0 <= index < len(slots), 'invalid array index')
    slot = slots[index]
    directory = root/'slots'/str(index)
    directory.mkdir(exist_ok=True)
    with task.controller(directory):
        if part_path(root, index).exists():
            return read_part(root, meta, slot, index)
        require(not (root/'profile.json').exists(), 'profile already published')
        cache = root/'evaluations'
        calls = 0

        def residual(x):
            nonlocal calls
            values = []
            for e in p['experiments']:
                if e['role'] != 'train':
                    continue
                calls += 1
                require(calls <= slot['limit'], 'array slot callback limit')
                req, _ = runner.request(e['spec'], x)
                static = dict(req)
                del static['parameters']
                require(runner.digest(runner.canonical(static)) ==
                        plan['inverse']['identity']['runtime_material'][e['name']], 'runtime drift')
                key = runner.digest(runner.canonical(req))
                with claim(root, key, req['timeout_seconds'] + 5):
                    folder = cache/key
                    require((folder/'success.json').is_file() or not any(folder.glob('attempt-*')),
                            'unresolved model attempt; inspect before recovery')
                    receipt = runner.run(e['spec'], x, cache)
                    require(receipt['key'] == key, 'model request changed')
                y = runner.numeric(receipt['responses'], len(e['observed']))
                values.extend((v-a)/s for v,a,s in zip(y, e['observed'], e['sigma']))
            return values

        result = profile.fit(p, residual, dict(slot['fixed']), slot['free'], [slot['seed']])
        require(load(root)[2] == meta, 'profile array changed during execution')
        part = task.seal(dict(array_sha256=expected, index=index, unit=slot['unit'],
                              start=slot['start'], callbacks=calls, trial=result['trials'][0]),
                         'part_sha256')
        task.write(part_path(root, index), part)
        return part


def finalize(root, expected):
    with task.controller(root):
        plan, p, meta, slots = load(root)
        before = snapshot(root, meta, slots)
        require(before['status_sha256'] == expected, 'stale profile array status')
        require(not before['pending'] and not before['locked'], 'incomplete profile array')
        result = profile.evaluate(root, plan, p, True)
        fits = [result['baseline'], *result['points']]
        ntrain = sum(e['role'] == 'train' for e in p['experiments'])
        for i, slot in enumerate(slots):
            part = read_part(root, meta, slot, i)
            trial = fits[slot['unit']]['trials'][slot['start']]
            require(task.canonical(trial) == task.canonical(part['trial']) and
                    trial['evaluations'] * ntrain == part['callbacks'], 'array trial replay mismatch')
        require(before == snapshot(root, meta, slots) and
                result['model_callbacks'] == before['completed_callbacks'], 'array changed during replay')
        if before['published']:
            require(task.canonical(task.read(root/'profile.json')) == task.canonical(result),
                    'published profile differs from replay')
        else:
            task.write(root/'profile.json', result)
        return result['view_sha256']


def script(root, expected, workers):
    state = status(root)
    require(state['status_sha256'] == expected, 'stale profile array status')
    indices = state['pending']
    require(indices and not state['locked'] and not state['published'], 'no dispatchable array')
    require(type(workers) is int and 1 <= workers <= len(indices), 'invalid worker limit')
    meta = state['array']
    cmd = [sys.executable, str(Path(__file__).resolve()), 'worker', '--root', str(root.resolve()),
           '--expected-array-sha256', meta['array_sha256']]
    require(all('\n' not in v and '\r' not in v for v in cmd), 'invalid script path')
    ranges = []
    for index in indices:
        if ranges and index == ranges[-1][1] + 1:
            ranges[-1][1] = index
        else:
            ranges.append([index, index])
    selection = ','.join(str(lo) if lo == hi else f'{lo}-{hi}' for lo, hi in ranges)
    return ('#!/bin/sh\n' + f'#SBATCH --array={selection}%{workers}\n' +
            f'#SBATCH --ntasks=1\n#SBATCH --cpus-per-task={meta["threads"]}\n' +
            'set -eu\nexec ' + shlex.join(cmd) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    start = sub.add_parser('prepare')
    start.add_argument('--problem', type=Path, required=True)
    start.add_argument('--request', type=Path, required=True)
    start.add_argument('--expected-plan-sha256', required=True)
    submit = sub.add_parser('script')
    submit.add_argument('--workers', type=int, required=True)
    run = sub.add_parser('worker')
    run.add_argument('--expected-array-sha256', required=True)
    finish = sub.add_parser('finalize')
    for cmd in (submit, finish):
        cmd.add_argument('--expected-status-sha256', required=True)
    for cmd in (start, submit, run, finish, sub.add_parser('status')):
        cmd.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        if args.command == 'prepare':
            result = prepare(args.problem, task.read(args.request), root, args.expected_plan_sha256)
        elif args.command == 'script':
            sys.stdout.buffer.write(script(root, args.expected_status_sha256, args.workers).encode())
            return
        elif args.command == 'worker':
            result = worker(root, int(os.environ['SLURM_ARRAY_TASK_ID']), args.expected_array_sha256)
        elif args.command == 'finalize':
            result = {'view_sha256': finalize(root, args.expected_status_sha256)}
        else:
            result = status(root)
        print(task.canonical(result).decode('ascii'))
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
