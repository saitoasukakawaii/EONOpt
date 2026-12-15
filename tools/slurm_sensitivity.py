"""Identity-bound sensitivity batches on the existing durable Slurm controller."""
import argparse
from pathlib import Path
import subprocess
import sys

import collect_design_responses as collection
import design_receipts as dr
import local_sensitivity as local
import sensitivity_batches as batches
import slurm_campaign as campaign

MAX_TASKS = 1000


def require(condition, message):
    dr.require(condition, message)


def grouping(manifest, invariant, batch):
    groups = {}
    for row in batch['rows']:
        req = local.request_for(invariant, manifest['parameters'], row['point'])
        key = local.request_key(req)
        if key not in groups:
            groups[key] = {'key': key, 'point': local.runner.numeric(
                row['point'], len(manifest['parameters'])), 'row_ids': []}
        groups[key]['row_ids'].append(row['id'])
    return list(groups.values())


def identity(manifest, plan, spec):
    expected, invariant, _ = local.evaluation_identity(spec, manifest)
    require(isinstance(plan, dict) and plan.get('evaluation_sha256') == expected,
            'evaluation identity mismatch')
    require(spec['responses'] == [item['name'] for item in plan['outputs']],
            'response name/order mismatch')
    collection.collect(manifest, plan, [])
    return invariant


def binding(manifest, plan, batch, groups):
    return {'schema': 'eonopt.slurm-sensitivity.v1',
            'design_sha256': manifest['design_sha256'],
            'collection_sha256': plan['collection_sha256'],
            'batch': batch, 'groups': groups}


def initialize(root, manifest, plan, spec, shards, size, index, workers,
               ranks, walltime, resources=None):
    invariant = identity(manifest, plan, spec)
    batch = batches.pending(manifest, plan, shards, size, index)
    groups = grouping(manifest, invariant, batch)
    require(len(groups) <= MAX_TASKS, 'too many distinct Slurm tasks; use smaller interval')
    if not groups:
        return {'initialized': False, 'pending_rows': 0, 'tasks': 0}
    require(type(workers) is int and 1 <= workers <= len(groups),
            'workers must be between one and the number of distinct tasks')
    root = Path(root).resolve()
    campaign.initialize(root, spec, [g['point'] for g in groups],
                        workers, ranks, walltime, resources,
                        expected_keys=[g['key'] for g in groups])
    value = binding(manifest, plan, batch, groups)
    # The campaign is not dispatchable via this wrapper until binding exists.
    batches.publish_shard(root / 'binding.json', value)
    frozen_manifest = campaign.read_json(root / 'manifest.json')
    frozen_manifest['sensitivity_binding_sha256'] = dr.file_digest(root / 'binding.json')
    campaign.write_json(root / 'manifest.json', frozen_manifest)
    return {'initialized': True, 'pending_rows': len(batch['rows']), 'tasks': len(groups),
            'campaign': str(root)}


def load_binding(root, manifest, plan):
    root = Path(root).resolve(strict=True)
    m, spec, points = campaign.load(root)
    invariant = identity(manifest, plan, spec)
    require(m.get('sensitivity_binding_sha256') == dr.file_digest(root / 'binding.json'),
            'sensitivity binding mismatch')
    saved = collection.read_json(root / 'binding.json')
    require(isinstance(saved, dict), 'invalid sensitivity binding')
    batch = saved.get('batch')
    batches.validate_batch(manifest, plan, batch)
    groups = grouping(manifest, invariant, batch)
    require(0 < len(groups) <= MAX_TASKS and
            dr.canonical(saved) == dr.canonical(binding(manifest, plan, batch, groups)),
            'sensitivity binding mismatch')
    require(dr.canonical(points) == dr.canonical([g['point'] for g in groups]) and
            campaign.frozen_keys(root, m) == [g['key'] for g in groups],
            'Slurm points or request keys differ from sensitivity binding')
    return m, spec, points, groups


def scheduler_status(root, manifest, plan, query=subprocess.check_output):
    _, _, _, groups = load_binding(root, manifest, plan)
    report = campaign.status(Path(root).resolve(), query)
    return {'schema': 'eonopt.slurm-sensitivity-status.v1',
            'collection_sha256': plan['collection_sha256'],
            'uncertain_submission': report['uncertain_submission'],
            'tasks': [dict(item, row_ids=groups[item['index']]['row_ids'])
                      for item in report['rows']]}


def dispatch(root, manifest, plan, retry_states=None,
             query=subprocess.check_output, execute=subprocess.check_output):
    load_binding(root, manifest, plan)
    return campaign.submit(Path(root).resolve(), retry=retry_states is not None,
                           query=query, execute=execute, retry_states=retry_states)


def dispatch_plan(root, manifest, plan, m, current, indices, retry_states, limit):
    require(type(limit) is int and limit > 0, 'positive task-attempt limit required')
    frozen, spec, _, groups = load_binding(root, manifest, plan)
    require(dr.canonical(frozen) == dr.canonical(m), 'campaign changed during preview')
    spent = sum(len(entry['indices']) for entry in m['submissions'])
    body = {
        'schema': 'eonopt.slurm-dispatch-preview.v1',
        'root': str(root), 'campaign_id': m['id'],
        'campaign_sha256': dr.digest(dr.canonical(m)),
        'collection_sha256': plan['collection_sha256'],
        'action': 'submit' if retry_states is None else 'retry',
        'retry_states': sorted(set(retry_states or [])),
        'status': current,
        'allocation': {'workers': m['workers'], 'ranks': m['ranks'],
                       'threads': spec.get('threads', 1), 'walltime': m['walltime'],
                       'resources': m.get('resources')},
        'tasks': [dict(index=i, row_ids=groups[i]['row_ids']) for i in indices],
        'budget': {'unit': 'array_task_attempts', 'used': spent,
                   'requested': len(indices), 'limit': limit},
        'eligible': bool(indices) and spent + len(indices) <= limit,
    }
    return dict(body, preview_sha256=dr.digest(dr.canonical(body)))


def preview(root, manifest, plan, limit, retry_states=None, query=subprocess.check_output):
    root = Path(root).resolve(strict=True)
    with campaign.exclusive(root):
        m, _, _, _ = load_binding(root, manifest, plan)
        current = campaign.status(root, query)
        indices = campaign.submission_indices(m, current, retry_states is not None, retry_states)
        return dispatch_plan(root, manifest, plan, m, current, indices, retry_states, limit)


def dispatch_approved(root, manifest, plan, limit, expected_sha256, retry_states=None,
                      query=subprocess.check_output, execute=subprocess.check_output):
    root = Path(root).resolve(strict=True)

    load_binding(root, manifest, plan)

    def check(m, current, indices):
        # Use the controller's actual selection while its exclusive lock is held.
        value = dispatch_plan(root, manifest, plan, m, current, indices, retry_states, limit)
        require(value['preview_sha256'] == expected_sha256, 'stale dispatch preview')
        require(value['eligible'], 'no eligible tasks or task-attempt budget exceeded')

    return campaign.submit(root, retry=retry_states is not None, query=query, execute=execute,
                           retry_states=retry_states, before_intent=check)


def harvest(root, manifest, plan, folder):
    """Import independently verified receipts without consulting or launching Slurm."""
    root = Path(root).resolve(strict=True)
    folder = Path(folder).resolve(strict=True)
    require(folder.is_dir() and folder != root and root not in folder.parents and
            folder not in root.parents, 'use separate campaign and shard directories')
    lock = folder / '.local-execution.lock'
    try:
        lock.mkdir()
    except FileExistsError:
        raise ValueError('collection controller locked; inspect before recovery') from None
    try:
        m, spec, points, groups = load_binding(root, manifest, plan)
        paths = batches.shard_paths([], folder)
        old, _ = collection.collect(manifest, plan, collection.read_shards(paths))
        missing = set(old['missing_row_ids'])
        responses = {}
        verified = 0
        for index, group in enumerate(groups):
            if not campaign.row_success(root, index, m, spec, points):
                continue
            row = collection.read_json(root / 'rows' / f'{index}.json')
            receipt = row['receipt']
            require(receipt['key'] == group['key'], 'unexpected receipt identity')
            values = local.runner.numeric(receipt['responses'], len(plan['outputs']))
            verified += 1
            for row_id in group['row_ids']:
                responses[row_id] = values
        def shard(wanted):
            return {'schema': 'eonopt.response-shard.v1',
                    'collection_sha256': plan['collection_sha256'],
                    'rows': [{'id': key, 'values': responses[key]}
                             for key in manifest['row_ids'] if key in wanted]}
        if responses:
            # Check even already accepted rows for conflicts before publishing.
            candidate = shard(set(responses))
            from itertools import chain
            collection.collect(manifest, plan, chain(collection.read_shards(paths), [candidate]))
        fresh = missing.intersection(responses)
        if fresh:
            value = shard(fresh)
            require(len(paths) < collection.MAX_SHARDS, 'shard count limit')
            require(sum(p.stat().st_size for p in paths) + len(dr.canonical(value)) + 1
                    <= collection.MAX_INPUT_BYTES, 'aggregate shard byte limit')
            name = 'slurm-' + dr.digest(dr.canonical(value)) + '.json'
            batches.publish_shard(folder / name, value)
        return {'schema': 'eonopt.slurm-harvest.v1',
                'collection_sha256': plan['collection_sha256'],
                'verified_tasks': verified, 'total_tasks': len(groups),
                'verified_rows': len(responses), 'new_rows': len(fresh),
                'complete': verified == len(groups)}
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init')
    commands.add_parser('submit')
    commands.add_parser('status')
    retry = commands.add_parser('retry')
    retry.add_argument('--state', action='append', choices=sorted(campaign.TERMINAL), required=True)
    approved = commands.add_parser('dispatch-approved')
    approved.add_argument('--preview-sha256', required=True)
    for cmd in (commands.add_parser('preview'), approved):
        cmd.add_argument('--max-task-attempts', type=int, required=True)
        cmd.add_argument('--state', action='append', choices=sorted(campaign.TERMINAL))
    collect = commands.add_parser('harvest')
    reconcile = commands.add_parser('reconcile')
    reconcile.add_argument('--intent', required=True)
    reconcile.add_argument('--job-id', required=True)
    init.add_argument('--spec', type=Path, required=True)
    init.add_argument('--batch-size', type=int, required=True)
    init.add_argument('--batch-index', type=int, required=True)
    init.add_argument('--workers', type=int, default=1)
    init.add_argument('--ranks', type=int, default=1)
    init.add_argument('--walltime', default='01:00:00')
    init.add_argument('--nodes', type=int)
    init.add_argument('--tasks-per-node', type=int)
    init.add_argument('--memory-mb', type=int)
    init.add_argument('--partition')
    for cmd in (init, collect):
        cmd.add_argument('--shards-dir', type=Path, required=True)
    for cmd in commands.choices.values():
        cmd.add_argument('--root', type=Path, required=True)
        cmd.add_argument('--manifest', type=Path, required=True)
        cmd.add_argument('--plan', type=Path, required=True)
    a = parser.parse_args()
    try:
        manifest = collection.read_json(a.manifest)
        plan = collection.read_json(a.plan)
        if a.command == 'init':
            resources = None
            if any(v is not None for v in (a.nodes, a.tasks_per_node, a.memory_mb, a.partition)):
                require(a.nodes is not None and a.tasks_per_node is not None,
                        'explicit nodes and tasks per node required')
                resources = {'nodes': a.nodes, 'tasks_per_node': a.tasks_per_node,
                             'memory_mb': a.memory_mb, 'partition': a.partition}
            folder = a.shards_dir.resolve(strict=True)
            root = a.root.resolve()
            require(folder.is_dir() and folder != root and root not in folder.parents and
                    folder not in root.parents, 'use separate campaign and shard directories')
            result = initialize(root, manifest, plan, collection.read_json(a.spec),
                                collection.read_shards(batches.shard_paths([], folder)),
                                a.batch_size, a.batch_index, a.workers, a.ranks,
                                a.walltime, resources)
        elif a.command == 'preview':
            result = preview(a.root, manifest, plan, a.max_task_attempts, a.state)
        elif a.command == 'dispatch-approved':
            result = dispatch_approved(a.root, manifest, plan, a.max_task_attempts,
                                       a.preview_sha256, a.state)
        elif a.command == 'harvest':
            result = harvest(a.root, manifest, plan, a.shards_dir)
        elif a.command == 'status':
            result = scheduler_status(a.root, manifest, plan)
        elif a.command == 'reconcile':
            load_binding(a.root, manifest, plan)
            result = campaign.reconcile(a.root, a.intent, a.job_id)
        else:
            result = dispatch(a.root, manifest, plan, getattr(a, 'state', None))
        sys.stdout.buffer.write(dr.canonical(result) + b'\n')
        return 0
    except (ValueError, RuntimeError, TypeError, KeyError, OSError, OverflowError,
            subprocess.SubprocessError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    sys.exit(main())
