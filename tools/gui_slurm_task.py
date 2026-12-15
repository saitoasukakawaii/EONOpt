"""Trusted GUI bridge for one initialized Sobol/Morris Slurm campaign."""
from pathlib import Path
import subprocess

import gui_view as gui
import inverse_task as external
import slurm_sensitivity as slurm

campaign = slurm.campaign
require = gui.require
KIND = 'slurm-sensitivity'


def register(d):
    folder = d['shards_dir']
    require(isinstance(folder, str) and Path(folder).is_absolute() and
            not Path(folder).is_symlink(), 'absolute shard directory required')
    folder = Path(folder).resolve(strict=True)
    root = d['root']
    require(folder.is_dir() and root.is_dir() and folder != root and
            folder not in root.parents and root not in folder.parents and
            all(folder not in d[k].parents for k in ('descriptor_path', 'manifest', 'plan')),
            'separate campaign, shard and source locations required')
    states = d['retry_states']
    require(isinstance(states, list) and
            all(isinstance(s, str) and s in campaign.TERMINAL for s in states) and
            len(states) == len(set(states)), 'invalid Slurm retry states')
    d['shards_dir'] = folder


def inputs(d):
    manifest = slurm.collection.read_json(d['manifest'])
    plan = slurm.collection.read_json(d['plan'])
    return d['root'], manifest, plan


def approval(d):
    return approval_body(d, slurm.load_binding(*inputs(d)))


def approval_body(d, binding):
    m, spec, _, groups = binding
    frozen = {k: v for k, v in m.items() if k != 'submissions'}
    body = {'schema': 'eonopt.gui-slurm-approval.v1', 'task_id': d['task_id'],
            'root': str(d['root']), 'shards_dir': str(d['shards_dir']),
            'manifest': str(d['manifest']), 'plan': str(d['plan']),
            'retry_states': d['retry_states'], 'max_task_attempts': d['max_task_attempts'],
            'campaign': frozen, 'threads': spec.get('threads', 1), 'tasks': len(groups)}
    return external.seal(body, 'approval_sha256')


def snapshot(d, locked, schema):
    root, manifest, plan = inputs(d)
    return interval_snapshot(d, locked, schema, manifest, plan)


def interval_snapshot(d, locked, schema, manifest, plan, shared=None):
    root = d['root']
    folder = d['shards_dir']
    with campaign.exclusive(root):
        binding = slurm.load_binding(root, manifest, plan)
        require(approval_body(d, binding)['approval_sha256'] == d['approval_sha256'],
                'Slurm approval mismatch')
        m, _, _, groups = binding
        current = campaign.status(root, subprocess.check_output)
        entries = m['submissions']
        pending = [e['id'] for e in entries if e['state'] == 'intent']
        states = d['retry_states'] if entries else None
        limit = d['max_task_attempts']
        preview = None
        if not current['uncertain_submission'] and states != []:
            indices = campaign.submission_indices(m, current, bool(entries), states)
            preview = slurm.dispatch_plan(root, manifest, plan, m, current, indices, states, limit)
        used = sum(len(e['indices']) for e in entries)
        if shared is None:
            paths = slurm.batches.shard_paths([], folder)
            collection, _ = slurm.collection.collect(manifest, plan, slurm.collection.read_shards(paths))
            missing = set(collection['missing_row_ids'])
            missing_sha = gui.digest(sorted(missing))
        else:
            collection, missing, missing_sha = shared
        tasks = [dict(row, row_ids=groups[row['index']]['row_ids']) for row in current['rows']]
        verified = [t for t in tasks if t['state'] == 'VERIFIED']
        actions = []
        if current['uncertain_submission']:
            phase = 'submission_uncertain'
            if len(pending) == 1:
                actions.append('reconcile')
        else:
            phase = 'monitoring' if entries else 'prepared'
            if len(verified) == len(tasks):
                phase = 'verified'
            if preview and preview['eligible'] and all(
                    set(t['row_ids']) <= missing for t in preview['tasks']):
                actions.append(preview['action'])
        if verified:
            actions.append('harvest')
        if locked or (folder / '.local-execution.lock').exists():
            phase, actions = 'locked', []
        body = {'schema': schema, 'kind': KIND, 'task_id': d['task_id'],
                'descriptor_sha256': d['descriptor_sha256'], 'approval_sha256': d['approval_sha256'],
                'task_sha256': d['approval_sha256'], 'state_sha256': gui.digest(m),
                'status': phase, 'attempt': len(entries), 'allowed_actions': actions,
                'budget': {'unit': 'array_task_attempts', 'cap': limit, 'reserved': used,
                           'remaining': max(0, limit - used)},
                'progress': {'tasks': tasks, 'verified_tasks': len(verified),
                             'collection_received': collection['received'],
                             'collection_complete': collection['complete'],
                             'missing_sha256': missing_sha},
                'jobs': [e.get('job_id') for e in entries], 'pending_intents': pending,
                'preview': preview, 'stationary': None, 'termination_reason': None,
                'scope': 'one Slurm interval and shared collection; no statistical audit'}
        return external.seal(body, 'status_sha256')


def operate(d, action, before, job_id):
    root, manifest, plan = inputs(d)
    binding = slurm.load_binding(root, manifest, plan)
    require(approval_body(d, binding)['approval_sha256'] == d['approval_sha256'] and
            gui.digest(binding[0]) == before['state_sha256'], 'Slurm approval or state changed')
    if action == 'harvest':
        return slurm.harvest(root, manifest, plan, d['shards_dir'])
    if action == 'reconcile':
        return campaign.reconcile(root, before['pending_intents'][0], job_id,
                                  query=subprocess.check_output)
    return slurm.dispatch_approved(root, manifest, plan, d['max_task_attempts'],
                                   before['preview']['preview_sha256'],
                                   d['retry_states'] if action == 'retry' else None,
                                   query=subprocess.check_output, execute=subprocess.check_output)
