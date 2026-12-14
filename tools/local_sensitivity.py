"""Run pending sensitivity batches using the existing verified solver cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys

import collect_design_responses as collection
import design_receipts as dr
import eonopt_run as runner
import sensitivity_batches as batches

MAX_WORKERS = 64


def require(condition, message):
    dr.require(condition, message)


def runtime_digest():
    return dr.file_digest(Path(runner.__file__).resolve(strict=True))


def evaluation_identity(spec, manifest):
    collection.validate_design(manifest)
    require(isinstance(spec, dict) and spec.get('deterministic') is True,
            'deterministic solver specification required')
    require(spec.get('parameters') == manifest['parameters'], 'parameter order mismatch')
    request, _ = runner.request(spec, manifest['points'][0])
    invariant = dict(request)
    del invariant['parameters']
    body = {'schema': 'eonopt.local-evaluation.v1', 'runner_sha256': runtime_digest(),
            'request': invariant}
    return dr.digest(dr.canonical(body)), invariant, body['runner_sha256']


def request_for(invariant, names, point):
    return dict(invariant, parameters=dict(zip(names, runner.numeric(point, len(names)))))


def request_key(request):
    return runner.digest(runner.canonical(request))


def failure_kind(exc):
    if isinstance(exc, subprocess.TimeoutExpired):
        return 'timeout'
    if isinstance(exc, (ValueError, OverflowError, KeyError, TypeError)):
        return 'invalid_input_or_response'
    if isinstance(exc, OSError):
        return 'io_error'
    return 'execution_or_integrity_error'


def execute(spec, manifest, plan, root, shards_dir, size, index, workers=1, *, expected_batch_sha256=None):
    """One controller per shard directory. Preserve each accepted group immediately."""
    require(type(workers) is int and 1 <= workers <= MAX_WORKERS, 'invalid worker count')
    root = Path(root).resolve()
    folder = Path(shards_dir).resolve(strict=True)
    require(folder.is_dir(), 'shards directory required')
    require(root != folder and folder not in root.parents,
            'solver cache must be outside shards directory')
    lock = folder / '.local-execution.lock'
    try:
        lock.mkdir()
    except FileExistsError:
        raise ValueError('controller locked; inspect running processes before recovery') from None
    try:
        require(isinstance(plan, dict), 'invalid collection plan')
        digest, invariant, runner_sha = evaluation_identity(spec, manifest)
        require(plan.get('evaluation_sha256') == digest, 'evaluation identity mismatch')
        require(spec.get('responses') == [x['name'] for x in plan['outputs']],
                'response order mismatch')
        paths = batches.shard_paths([], folder)
        batch = batches.pending(manifest, plan, collection.read_shards(paths), size, index)
        if expected_batch_sha256 is not None:
            require(batch['batch_sha256'] == expected_batch_sha256,
                    'approved pending batch changed; no dispatch')
        groups = {}
        for row in batch['rows']:
            req = request_for(invariant, manifest['parameters'], row['point'])
            key = request_key(req)
            groups.setdefault(key, []).append(row)
        # The existing collection was validated once. Group membership comes only
        # from that trusted pending batch; do not rehash the full design per row.
        require(len(paths) + len(groups) <= collection.MAX_SHARDS, 'shard count limit')
        published_bytes = sum(path.stat().st_size for path in paths)
        accepted = 0
        cached = 0
        new = 0
        failures = []

        def evaluate(key, rows):
            require(runtime_digest() == runner_sha, 'runner source changed')
            req, _ = runner.request(spec, rows[0]['point'])
            require(request_key(req) == key, 'solver identity changed')
            receipt = runner.run(spec, rows[0]['point'], root)
            require(receipt.get('key') == key and receipt.get('status') == 'success',
                    'solver receipt identity mismatch')
            require(runtime_digest() == runner_sha, 'runner source changed')
            req, _ = runner.request(spec, rows[0]['point'])
            require(request_key(req) == key, 'solver identity changed')
            values = runner.numeric(receipt['responses'], len(plan['outputs']))
            return values, receipt.get('cache_hit') is True

        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(evaluate, key, rows): (key, rows)
                    for key, rows in groups.items()}
            for future in as_completed(jobs):
                key, rows = jobs[future]
                ids = [row['id'] for row in rows]
                phase = 'solve'
                try:
                    values, hit = future.result()
                    phase = 'publish'
                    shard = {'schema': 'eonopt.response-shard.v1',
                             'collection_sha256': plan['collection_sha256'],
                             'rows': [{'id': row_id, 'values': values} for row_id in ids]}
                    size_bytes = len(dr.canonical(shard)) + 1
                    require(published_bytes + size_bytes <= collection.MAX_INPUT_BYTES,
                            'aggregate shard byte limit')
                    name = dr.digest(dr.canonical([plan['collection_sha256'], key, ids]))
                    batches.publish_shard(folder / ('local-' + name + '.json'), shard)
                    published_bytes += size_bytes
                    accepted += len(ids)
                    cached += int(hit)
                    new += int(not hit)
                except (ValueError, OverflowError, TypeError, KeyError,
                        RuntimeError, OSError, subprocess.SubprocessError) as exc:
                    failures.append({'row_ids': ids, 'request_sha256': key,
                                     'kind': failure_kind(exc), 'phase': phase})
        # Report in native order, not completion order.
        order = {row['id']: i for i, row in enumerate(batch['rows'])}
        failures.sort(key=lambda x: order[x['row_ids'][0]])
        return {'schema': 'eonopt.local-execution-status.v1',
                'collection_sha256': plan['collection_sha256'],
                'batch_sha256': batch['batch_sha256'], 'batch_index': index,
                'pending_at_start': len(batch['rows']), 'accepted_rows': accepted,
                'unique_requests': len(groups), 'accepted_new_requests': new,
                'accepted_cache_hits': cached, 'failures': failures,
                'complete': accepted == len(batch['rows'])}
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    identity = commands.add_parser('identity')
    run = commands.add_parser('execute')
    for cmd in (identity, run):
        cmd.add_argument('--manifest', type=Path, required=True)
        cmd.add_argument('--spec', type=Path, required=True)
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--root', type=Path, required=True)
    run.add_argument('--shards-dir', type=Path, required=True)
    run.add_argument('--batch-size', type=int, required=True)
    run.add_argument('--batch-index', type=int, required=True)
    run.add_argument('--workers', type=int, default=1)
    a = parser.parse_args()
    try:
        manifest = collection.read_json(a.manifest)
        spec = collection.read_json(a.spec)
        if a.command == 'identity':
            value, _, _ = evaluation_identity(spec, manifest)
            result = {'evaluation_sha256': value}
        else:
            result = execute(spec, manifest, collection.read_json(a.plan), a.root,
                             a.shards_dir, a.batch_size, a.batch_index, a.workers)
        sys.stdout.buffer.write(dr.canonical(result) + b'\n')
        if a.command == 'execute' and not result['complete']:
            return 2
        return 0
    except (ValueError, TypeError, KeyError, OverflowError, RuntimeError, OSError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    sys.exit(main())
