"""Coordinate approved Slurm sensitivity intervals sharing one collection."""
import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys

import gui_view as gui
import inverse_task as external
import gui_task as task
import gui_slurm_task as cluster
import sensitivity_reference as reference
import collect_design_responses as collection
import design_receipts as dr
import sensitivity_batches as batches

require = dr.require
SCHEMA = 'eonopt.slurm-study.v1'


@contextmanager
def opened(path):
    path = Path(path).resolve(strict=True)
    raw = dr.bounded_read(path)
    config = dr.parse(raw)
    require(isinstance(config, dict) and config.get('schema') == SCHEMA and
            set(config) == {'schema', 'descriptors', 'space', 'max_task_attempts'},
            'invalid Slurm study')
    cap = config['max_task_attempts']
    paths = config['descriptors']
    require(type(cap) is int and 0 < cap <= 100000000 and
            isinstance(paths, list) and 1 <= len(paths) <= 256, 'invalid study budget or size')
    members = [task.descriptor(task.local_path(p)) for p in paths]
    require(all(d['kind'] == cluster.KIND for d in members), 'Slurm descriptors required')
    require(all(len({d[k] for d in members}) == 1 for k in ('manifest', 'plan', 'shards_dir')),
            'study requires shared design, plan and shards')
    require(all(len({d[k] for d in members}) == len(members) for k in ('task_id', 'root')),
            'duplicate campaign or task ID')
    space_path = task.local_path(config['space'])
    folder = members[0]['shards_dir']
    roots = {d['root'] for d in members}
    sources = [path, space_path] + [d['descriptor_path'] for d in members]
    require(all(not (roots & set(p.parents)) and folder not in p.parents for p in sources)
            and all(not (roots & set(p.parents)) for p in roots), 'nested study paths')
    with ExitStack() as locks:
        for d in sorted(members, key=lambda d: str(d['root'])):
            locks.enter_context(task.adapter_lock(d))
        _, manifest, plan = cluster.inputs(members[0])
        space = dr.bounded_read(space_path)
        require(dr.digest(space) == manifest['space_sha256'], 'study space mismatch')
        require(dr.file_digest(path) == dr.digest(raw), 'study changed while locking')
        yield members, manifest, plan, space, cap, dr.digest(raw)


def collected(folder, manifest, plan):
    paths = batches.shard_paths([], folder)
    return collection.collect(manifest, plan, collection.read_shards(paths))


def snapshot(members, manifest, plan, space, cap, config_sha):
    folder = members[0]['shards_dir']
    progress, _ = collected(folder, manifest, plan)
    missing = set(progress['missing_row_ids'])
    shared = progress, missing, gui.digest(sorted(missing))
    states = []
    for d in members:
        task.unchanged(d)
        states.append(cluster.interval_snapshot(d, False, task.STATUS, manifest, plan, shared))
    for d in members:
        task.unchanged(d)
    covered = set()
    used = sum(s['budget']['reserved'] for s in states)
    uncertain = any(s['pending_intents'] for s in states)
    remaining = max(0, cap - used)
    selections = []
    for s in states:
        ids = {row for t in s['progress']['tasks'] for row in t['row_ids']}
        require(covered.isdisjoint(ids), 'overlapping study rows')
        covered.update(ids)
        preview = s['preview']
        if (not uncertain and preview and preview['action'] in s['allowed_actions']
                and preview['budget']['requested'] <= remaining):
            selections.append({'task_id': s['task_id'], 'action': preview['action'],
                               'attempts': preview['budget']['requested']})
    require(covered.issuperset(missing), 'missing rows outside registered intervals')
    require(progress == collected(folder, manifest, plan)[0], 'collection changed during study snapshot')
    progress.pop('missing_row_ids')
    body = {'schema': 'eonopt.slurm-study-status.v1', 'study_sha256': config_sha,
            'collection': progress, 'members': states, 'dispatch_options': selections,
            'budget': {'unit': 'array_task_attempts', 'cap': cap, 'reserved': used,
                       'remaining': remaining}, 'uncertain_submission': uncertain}
    require(len(dr.canonical(body)) < gui.VIEW_LIMIT, 'study status too large')
    return external.seal(body, 'status_sha256')


def status(path):
    with opened(path) as study:
        return snapshot(*study)


def operate(path, action, expected, task_id=None):
    require(action in ('submit', 'retry', 'harvest-all') and
            ((action == 'harvest-all') == (task_id is None)), 'invalid study action or task ID')
    with opened(path) as study:
        members, manifest, plan, space, _, _ = study
        before = snapshot(*study)
        require(before['status_sha256'] == expected, 'stale study status')
        reports = {}
        analysis = None
        if action != 'harvest-all':
            require(any(o['task_id'] == task_id and o['action'] == action
                        for o in before['dispatch_options']), 'study blocks dispatch')
            i = next(i for i, d in enumerate(members) if d['task_id'] == task_id)
            reports[task_id] = cluster.operate(members[i], action, before['members'][i], None)
        else:
            for d, s in zip(members, before['members']):
                if 'harvest' in s['allowed_actions']:
                    reports[d['task_id']] = cluster.operate(d, 'harvest', s, None)
            progress, responses = collected(members[0]['shards_dir'], manifest, plan)
            if responses is not None:
                values = reference.reconstruct(space, manifest['method'], manifest['count'],
                                               manifest['levels'], manifest['parameters'],
                                               manifest['points'], [r['values'] for r in responses['rows']])
                analysis = {'method': manifest['method'], 'parameters': manifest['parameters'],
                            'outputs': plan['outputs'], 'indices': values,
                            'responses_sha256': progress['responses_sha256'],
                            'source': 'sensitivity_reference'}
        return external.seal({'schema': 'eonopt.slurm-study-result.v1', 'action': action,
                                   'status_sha256': expected, 'reports': reports,
                                   'collection_sha256': plan['collection_sha256'],
                                   'analysis': analysis}, 'result_sha256')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'submit', 'retry', 'harvest-all'])
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--task-id')
    parser.add_argument('--expected-status-sha256')
    args = parser.parse_args()
    try:
        if args.action == 'status':
            require(args.task_id is None and args.expected_status_sha256 is None,
                    'status accepts only --study')
            value = status(args.study)
        else:
            require(task.approved_hash(args.expected_status_sha256), 'status digest required')
            value = operate(args.study, args.action, args.expected_status_sha256, args.task_id)
        sys.stdout.buffer.write(dr.canonical(value) + b'\n')
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
