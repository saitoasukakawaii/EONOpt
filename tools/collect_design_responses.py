"""Deterministic partial-response collection for identity-bound native designs."""
import argparse
from pathlib import Path
import sys

import design_receipts as dr

MAX_SHARDS = 100_000
MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_RETRY_CELLS = 8 * dr.MAX_CELLS


def sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def require(condition, message):
    dr.require(condition, message)


def finite(value):
    try:
        return dr.finite(value)
    except OverflowError:
        return False


def validate_design(m):
    keys = {'schema', 'method', 'count', 'seed', 'levels', 'space_sha256', 'cli_sha256',
            'parameters', 'points', 'design_sha256', 'row_ids'}
    require(isinstance(m, dict) and set(m) == keys and m['schema'] == 'eonopt.design.v1',
            'invalid design fields')
    method, count, seed, levels = (m[k] for k in ('method', 'count', 'seed', 'levels'))
    require(method in ('sobol', 'morris') and type(count) is int and 2 <= count <= dr.MAX_ROWS
            and type(seed) is int and 0 <= seed < 2**64, 'invalid design settings')
    require((method == 'sobol' and levels is None) or
            (method == 'morris' and type(levels) is int and 4 <= levels <= 64 and levels % 2 == 0),
            'invalid design levels')
    require(all(sha(m[k]) for k in ('space_sha256', 'cli_sha256', 'design_sha256')),
            'invalid design digest')
    names = m['parameters']
    require(isinstance(names, list) and 0 < len(names) <= dr.MAX_COLUMNS
            and all(isinstance(x, str) and x and not any(c.isspace() for c in x) for x in names)
            and len(set(names)) == len(names), 'invalid parameter names')
    dim = len(names)
    n = count * (dim + (2 if method == 'sobol' else 1))
    require(n <= dr.MAX_ROWS and n * dim <= dr.MAX_CELLS, 'design size limit')
    points = m['points']
    require(isinstance(points, list) and len(points) == n and
            all(isinstance(p, list) and len(p) == dim and all(map(finite, p)) for p in points),
            'invalid design points')
    body = {k: v for k, v in m.items() if k not in ('design_sha256', 'row_ids')}
    h = dr.digest(dr.canonical(body))
    require(h == m['design_sha256'], 'design digest mismatch')
    require(m['row_ids'] == [dr.digest(f'{h}:{i}'.encode('ascii')) for i in range(n)],
            'design row identity mismatch')


def make_plan(manifest, outputs, evaluation_sha256):
    validate_design(manifest)
    require(sha(evaluation_sha256), 'invalid evaluation digest')
    require(isinstance(outputs, list) and 0 < len(outputs) <= dr.MAX_COLUMNS and
            all(isinstance(x, dict) and set(x) == {'name', 'unit'} and
                all(isinstance(x[k], str) and 0 < len(x[k].strip()) <= 256 and
                    x[k] == x[k].strip() for k in ('name', 'unit')) for x in outputs),
            'invalid output metadata')
    require(len({x['name'] for x in outputs}) == len(outputs), 'duplicate output name')
    require(len(manifest['row_ids']) * len(outputs) <= dr.MAX_CELLS, 'response size limit')
    body = {'schema': 'eonopt.collection-plan.v1', 'design_sha256': manifest['design_sha256'],
            'evaluation_sha256': evaluation_sha256, 'outputs': outputs}
    return dict(body, collection_sha256=dr.digest(dr.canonical(body)))


def collect(manifest, plan, shards):
    require(isinstance(plan, dict), 'invalid collection plan')
    expected_plan = make_plan(manifest, plan.get('outputs'), plan.get('evaluation_sha256'))
    require(dr.canonical(expected_plan) == dr.canonical(plan), 'collection plan mismatch')
    ids = manifest['row_ids']
    expected = set(ids)
    width = len(plan['outputs'])
    seen = {}
    retries = 0
    cells = 0
    for i, shard in enumerate(shards, 1):
        require(i <= MAX_SHARDS, 'shard count limit')
        require(isinstance(shard, dict) and set(shard) == {'schema', 'collection_sha256', 'rows'}
                and shard['schema'] == 'eonopt.response-shard.v1' and
                shard['collection_sha256'] == plan['collection_sha256'], 'shard identity mismatch')
        rows = shard['rows']
        require(isinstance(rows, list) and 0 < len(rows) <= len(ids), 'invalid shard size')
        cells += len(rows) * width
        require(cells <= MAX_RETRY_CELLS, 'aggregate retry cell limit')
        local = set()
        for row in rows:
            require(isinstance(row, dict) and set(row) == {'id', 'values'}, 'invalid shard row')
            key, values = row['id'], row['values']
            require(isinstance(key, str) and key in expected and key not in local,
                    'unknown or duplicate within shard row id')
            local.add(key)
            require(isinstance(values, list) and len(values) == width and all(map(finite, values)),
                    'invalid shard values')
            if key in seen:
                require(dr.canonical(seen[key]) == dr.canonical(values), 'conflicting retry: ' + key)
                retries += 1
            else:
                seen[key] = values
    missing = [key for key in ids if key not in seen]
    status = {'schema': 'eonopt.collection-status.v1', 'collection_sha256': plan['collection_sha256'],
              'expected': len(ids), 'received': len(seen), 'retry_rows': retries,
              'missing_row_ids': missing, 'complete': not missing}
    result = None
    if not missing:
        result = {'schema': 'eonopt.responses.v1', 'design_sha256': manifest['design_sha256'],
                  'outputs': plan['outputs'], 'rows': [{'id': key, 'values': seen[key]} for key in ids]}
        dr.ordered_table(manifest, result)
        status['responses_sha256'] = dr.digest(dr.canonical(result))
    return status, result


def read_shards(paths):
    total = 0
    for path in paths:
        data = dr.bounded_read(path)
        total += len(data)
        require(total <= MAX_INPUT_BYTES, 'aggregate shard byte limit')
        yield dr.parse(data)


def read_json(path):
    return dr.parse(dr.bounded_read(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--outputs', type=Path, required=True)
    prepare.add_argument('--evaluation-sha256', required=True)
    for name in ('status', 'collect'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--plan', type=Path, required=True)
        cmd.add_argument('--shard', type=Path, action='append', default=[])
        cmd.add_argument('--shards-dir', type=Path)
    for name, cmd in commands.choices.items():
        cmd.add_argument('--manifest', type=Path, required=True)
        if name != 'status':
            cmd.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    try:
        m = read_json(a.manifest)
        inputs = [a.manifest]
        if a.command == 'prepare':
            inputs.append(a.outputs)
            result = make_plan(m, read_json(a.outputs), a.evaluation_sha256)
        else:
            inputs.append(a.plan)
            paths = list(a.shard)
            if a.shards_dir is not None:
                require(a.shards_dir.is_dir(), 'shards directory not found')
                for path in a.shards_dir.glob('*.json'):
                    paths.append(path)
                    require(len(paths) <= MAX_SHARDS, 'shard count limit')
            require(len(paths) <= MAX_SHARDS, 'shard count limit')
            paths = sorted({p.resolve(strict=True) for p in paths})
            inputs.extend(paths)
            status, result = collect(m, read_json(a.plan), read_shards(paths))
            if a.command == 'status':
                sys.stdout.buffer.write(dr.canonical(status) + b'\n')
                return
            require(result is not None, 'incomplete response collection')
        require(all(a.output.resolve() != p.resolve() for p in inputs), 'output aliases input')
        dr.atomic_json(a.output, result)
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
