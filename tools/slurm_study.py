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
import sensitivity_delivery as delivery
import sensitivity_view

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


def evidence_source(path, study):
    members, manifest, plan, space, _, config_sha = study
    require(dr.file_digest(Path(path)) == config_sha, 'study configuration changed')
    folder = members[0]['shards_dir']
    require(not (folder / '.local-execution.lock').exists(), 'collection locked')
    progress, responses = collected(folder, manifest, plan)
    require(progress['complete'], 'incomplete study responses')
    values = {r['id']: r['values'] for r in responses['rows']}
    ledgers = []
    for d in members:
        task.unchanged(d)
        root = d['root']
        ledger = collection.read_json(root / 'manifest.json')
        binding = collection.read_json(root / 'binding.json')
        require(ledger['sensitivity_binding_sha256'] == dr.file_digest(root / 'binding.json'),
                'study binding changed')
        row_hashes = []
        for index, group in enumerate(binding['groups']):
            row = collection.read_json(root / 'rows' / f'{index}.json')
            receipt = row['receipt']
            require(row['campaign'] == ledger['id'] and receipt['key'] == group['key'] and
                    all(dr.canonical(values[k]) == dr.canonical(receipt['responses'])
                        for k in group['row_ids']), 'study response conflicts with worker receipt')
            row_hashes.append(gui.digest(row))
        ledgers.append({'task_id': d['task_id'], 'descriptor_sha256': d['descriptor_sha256'],
                        'ledger_sha256': gui.digest(ledger), 'rows_sha256': gui.digest(row_hashes)})
    source = {'study_sha256': config_sha, 'members': ledgers,
              'collection_sha256': plan['collection_sha256'],
              'responses_sha256': progress['responses_sha256']}
    return source, [{'schema': 'eonopt.response-shard.v1',
                     'collection_sha256': plan['collection_sha256'], 'rows': responses['rows']}]


def evidence(path, directory, action, expected=None, cli=None, *, sampling=None):
    """Publish a recoverable native reduction and independently replay its audit."""
    require(sampling is None or action == 'workbench', 'sampling requires workbench')
    writing = action == 'finalize'
    require(action in ('finalize', 'verify', 'view', 'workbench') and
            (task.approved_hash(expected) if writing else expected is None and cli is None),
            'finalize requires status approval; verify/view take no CLI or approval')
    directory = Path(directory)
    require(not directory.is_symlink(), 'symlink evidence directory')
    directory = directory.resolve()
    with opened(path) as study:
        members, manifest, plan, space, _, _ = study
        roots = [d['root'] for d in members] + [members[0]['shards_dir']]
        require(all(directory != r and r not in directory.parents and directory not in r.parents
                    for r in roots), 'use a separate study evidence directory')
        checkpoint = directory / 'reduction.json'
        marker = directory / 'audited.json'
        require(not checkpoint.is_symlink() and not marker.is_symlink(), 'symlink evidence file')
        if writing:
            before = snapshot(*study)
            require(before['status_sha256'] == expected, 'stale study status')
            require(not before['uncertain_submission'] and
                    all(s['status'] == 'verified' for s in before['members']),
                    'all intervals must be verified with no uncertain submission')
        source, shards = evidence_source(path, study)
        if writing:
            require(before['collection']['responses_sha256'] == source['responses_sha256'] and
                    all(s['state_sha256'] == m['ledger_sha256']
                        for s, m in zip(before['members'], source['members'])),
                    'response collection changed after approval')
        if cli is not None:
            cli = Path(cli).resolve(strict=True)
            require(dr.file_digest(cli) == manifest['cli_sha256'], 'native CLI identity mismatch')
        if checkpoint.exists() or not writing:
            saved = collection.read_json(checkpoint)
            require(isinstance(saved, dict) and set(saved) == {'source', 'schema', 'delivery'} and
                    saved['source'] == source and saved['schema'] ==
                    'eonopt.study-reduction.v1', 'study evidence source mismatch')
            receipt = saved['delivery']
        else:
            require(not marker.exists(), 'audited study missing reduction')
            require(cli is not None, 'native CLI required for first reduction')
            receipt = delivery.finalize(cli, space, manifest, plan, shards)
            saved = {'schema': 'eonopt.study-reduction.v1', 'source': source, 'delivery': receipt}
            require(evidence_source(path, study)[0] == source, 'study changed during reduction')
            directory.mkdir(exist_ok=True)
            batches.publish_shard(checkpoint, saved)
        # This rebuilds the reference independently of the native program.
        view = gui.envelope('sensitivity', sensitivity_view.build(space, manifest, plan, shards, receipt))
        report = external.seal({'schema': 'eonopt.study-audit.v1', 'source': source,
                                'reduction_sha256': gui.digest(saved),
                                'audit_sha256': view['payload']['source']['audit_sha256'],
                                'envelope_sha256': view['envelope_sha256']}, 'report_sha256')
        require(evidence_source(path, study)[0] == source and
                dr.canonical(collection.read_json(checkpoint)) == dr.canonical(saved),
                'study evidence changed during audit')
        if writing:
            batches.publish_shard(marker, report)
        else:
            require(marker.is_file() and dr.canonical(collection.read_json(marker)) == dr.canonical(report),
                    'missing or mismatched study audit')
        if action == 'workbench':
            import sensitivity_workbench
            if sampling is not None:
                import sensitivity_uncertainty
                sample = sensitivity_uncertainty.report(space, manifest, plan, shards, receipt, **sampling)
                payload = sensitivity_view.build(space, manifest, plan, shards, receipt, sample)
                require(evidence_source(path, study)[0] == source, 'study changed during sampling')
                view = gui.envelope('sensitivity', payload)
            return gui.envelope('sensitivity-workbench',
                                sensitivity_workbench.build({manifest['method']: view['payload']}))
        return view if action == 'view' else report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'submit', 'retry', 'harvest-all', 'finalize', 'verify', 'view', 'workbench'])
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--task-id')
    parser.add_argument('--expected-status-sha256')
    parser.add_argument('--evidence-dir', type=Path)
    parser.add_argument('--cli', type=Path)
    parser.add_argument('--replicates', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--confidence', type=float)
    parser.add_argument('--prefix-count', type=int, action='append', dest='prefixes')
    args = parser.parse_args()
    try:
        controls = {k: getattr(args, k) for k in ('replicates', 'seed', 'confidence', 'prefixes')
                    if getattr(args, k) is not None}
        require(not controls or (args.action == 'workbench' and 'replicates' in controls),
                'sampling options require workbench and --replicates')
        audit = args.action in ('finalize', 'verify', 'view', 'workbench')
        require(audit or (args.evidence_dir is None and args.cli is None), 'unexpected evidence options')
        if audit:
            require(args.evidence_dir is not None and args.task_id is None, 'study evidence directory required')
            value = evidence(args.study, args.evidence_dir, args.action, args.expected_status_sha256, args.cli,
                             sampling=controls or None)
        elif args.action == 'status':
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
