"""Fixed native-row task batches and checked conversion of worker results."""
import argparse
from pathlib import Path
import os
import tempfile

import collect_design_responses as collection
import design_receipts as dr

MAX_BATCH_ROWS = 10_000


def require(condition, message):
    dr.require(condition, message)


def interval(manifest, size, index):
    require(type(size) is int and 1 <= size <= MAX_BATCH_ROWS, 'invalid batch size')
    count = len(manifest['row_ids'])
    require(type(index) is int and 0 <= index < (count + size - 1) // size,
            'invalid batch index')
    return index * size, min((index + 1) * size, count)


def batch_body(manifest, plan, size, index, wanted):
    start, stop = interval(manifest, size, index)
    rows = [{'id': manifest['row_ids'][i], 'point': manifest['points'][i]}
            for i in range(start, stop) if manifest['row_ids'][i] in wanted]
    return {'schema': 'eonopt.pending-batch.v1',
            'design_sha256': manifest['design_sha256'],
            'collection_sha256': plan['collection_sha256'],
            'evaluation_sha256': plan['evaluation_sha256'],
            'parameters': manifest['parameters'], 'outputs': plan['outputs'],
            'batch_size': size, 'batch_index': index,
            'start': start, 'stop': stop, 'rows': rows}


def signed_batch(body):
    return dict(body, batch_sha256=dr.digest(dr.canonical(body)))


def pending(manifest, plan, shards, size, index):
    """Filter an immutable native row interval using accepted shard contents."""
    status, _ = collection.collect(manifest, plan, shards)
    return signed_batch(batch_body(manifest, plan, size, index,
                                   set(status['missing_row_ids'])))


def validate_batch(manifest, plan, batch):
    # Rebuild from trusted inputs; the digest alone is not sufficient.
    collection.collect(manifest, plan, [])
    require(isinstance(batch, dict) and isinstance(batch.get('rows'), list),
            'invalid batch fields')
    rows = batch['rows']
    require(len(rows) <= MAX_BATCH_ROWS and all(isinstance(row, dict) and
            set(row) == {'id', 'point'} and isinstance(row['id'], str)
            for row in rows), 'invalid batch rows')
    wanted = {row['id'] for row in rows}
    require(len(wanted) == len(rows), 'duplicate batch row')
    expected = signed_batch(batch_body(manifest, plan, batch.get('batch_size'),
                                        batch.get('batch_index'), wanted))
    require(dr.canonical(expected) == dr.canonical(batch), 'batch identity mismatch')
    return [row['id'] for row in expected['rows']]


def accept(manifest, plan, batch, result):
    """Convert a nonempty, possibly partial result into a normal collection shard."""
    assigned = validate_batch(manifest, plan, batch)
    require(isinstance(result, dict) and set(result) == {'schema', 'batch_sha256', 'rows'}
            and result['schema'] == 'eonopt.batch-result.v1'
            and result['batch_sha256'] == batch['batch_sha256'], 'result batch mismatch')
    rows = result['rows']
    require(isinstance(rows, list) and 0 < len(rows) <= len(assigned),
            'invalid result size')
    expected = set(assigned)
    by_id = {}
    for row in rows:
        require(isinstance(row, dict) and set(row) == {'id', 'values'}
                and isinstance(row['id'], str) and row['id'] in expected
                and row['id'] not in by_id, 'foreign or duplicate result row')
        by_id[row['id']] = row
    shard = {'schema': 'eonopt.response-shard.v1',
             'collection_sha256': plan['collection_sha256'],
             'rows': [by_id[key] for key in assigned if key in by_id]}
    # Use the existing collection validator for output widths, finite values, etc.
    collection.collect(manifest, plan, [shard])
    return shard


def shard_paths(explicit, folder):
    paths = list(explicit)
    if folder is not None:
        require(folder.is_dir(), 'shards directory not found')
        for path in folder.glob('*.json'):
            paths.append(path)
            require(len(paths) <= collection.MAX_SHARDS, 'shard count limit')
    require(len(paths) <= collection.MAX_SHARDS, 'shard count limit')
    return sorted({path.resolve(strict=True) for path in paths})


def publish_shard(path, value):
    """Atomically publish once, including concurrent identical retry attempts."""
    data = dr.canonical(value) + b'\n'
    require(len(data) <= dr.MAX_BYTES, 'output byte limit')
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.eonopt-shard-')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        try:
            os.link(tmp, path)
        except FileExistsError:
            require(dr.canonical(collection.read_json(path)) == dr.canonical(value),
                    'existing shard differs')
    finally:
        os.unlink(tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('pending')
    export.add_argument('--batch-size', type=int, required=True)
    export.add_argument('--batch-index', type=int, required=True)
    export.add_argument('--shard', type=Path, action='append', default=[])
    export.add_argument('--shards-dir', type=Path)
    ingest = commands.add_parser('accept')
    ingest.add_argument('--batch', type=Path, required=True)
    ingest.add_argument('--result', type=Path, required=True)
    for cmd in (export, ingest):
        cmd.add_argument('--manifest', type=Path, required=True)
        cmd.add_argument('--plan', type=Path, required=True)
        cmd.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    try:
        manifest = collection.read_json(a.manifest)
        plan = collection.read_json(a.plan)
        inputs = [a.manifest, a.plan]
        if a.command == 'pending':
            paths = shard_paths(a.shard, a.shards_dir)
            inputs.extend(paths)
            if a.shards_dir is not None:
                require(a.output.resolve().parent != a.shards_dir.resolve(),
                        'batch output must be outside shards directory')
            value = pending(manifest, plan, collection.read_shards(paths),
                            a.batch_size, a.batch_index)
        else:
            inputs.extend([a.batch, a.result])
            value = accept(manifest, plan, collection.read_json(a.batch),
                           collection.read_json(a.result))
        require(all(a.output.resolve() != path.resolve() for path in inputs),
                'output aliases input')
        # A worker shard is an immutable input to later collection; don't replace
        # a different accepted shard. Identical retries are allowed.
        if a.command == 'accept':
            publish_shard(a.output, value)
        else:
            dr.atomic_json(a.output, value)
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
