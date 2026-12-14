"""Identity-bound, out-of-order response replay for the native design CLI."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

MAX_BYTES = 64 * 1024 * 1024
MAX_ROWS = 100_000
MAX_CELLS = 1_000_000
MAX_COLUMNS = 256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError('nonfinite JSON constant: ' + value)


def parse(data):
    require(len(data) <= MAX_BYTES, 'JSON byte limit')
    return json.loads(data, object_pairs_hook=unique_object,
                      parse_constant=invalid_constant)


def bounded_read(path):
    with Path(path).open('rb') as f:
        data = f.read(MAX_BYTES + 1)
    require(len(data) <= MAX_BYTES, 'input byte limit')
    return data


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def native(cli, args):
    proc = subprocess.run([str(cli), *map(str, args)], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return parse(proc.stdout)


def create_manifest(cli, space, method, count, seed, levels=None):
    require(method in ('sobol', 'morris'), 'unknown design method')
    require(type(count) is int and 2 <= count <= MAX_ROWS, 'invalid count')
    require(type(seed) is int and 0 <= seed < 2**64, 'invalid seed')
    require((method == 'sobol' and levels is None) or
            (method == 'morris' and type(levels) is int and
             4 <= levels <= 64 and levels % 2 == 0), 'invalid levels')
    names = [line.split()[0] for line in space.decode('utf-8').splitlines()
             if line and not line.startswith('#') and line.split()]
    dim = len(names)
    rows = count * (dim + (2 if method == 'sobol' else 1))
    require(0 < dim <= MAX_COLUMNS and len(set(names)) == dim and
            rows <= MAX_ROWS and rows * dim <= MAX_CELLS, 'design size/name limit')
    binary_sha = file_digest(cli)
    with tempfile.TemporaryDirectory() as folder:
        snapshot = Path(folder) / 'space.txt'
        snapshot.write_bytes(space)
        args = [method + '-design', snapshot, count, seed]
        if levels is not None:
            args.append(levels)
        points = native(cli, args)
    require(file_digest(cli) == binary_sha, 'native CLI changed during design')
    require(isinstance(points, list) and len(points) == rows and
            all(isinstance(p, list) and len(p) == dim and all(map(finite, p))
                for p in points), 'invalid native design')
    body = {'schema': 'eonopt.design.v1', 'method': method, 'count': count,
            'seed': seed, 'levels': levels, 'space_sha256': digest(space),
            'cli_sha256': binary_sha, 'parameters': names, 'points': points}
    design_sha = digest(canonical(body))
    body['design_sha256'] = design_sha
    body['row_ids'] = [digest(f'{design_sha}:{i}'.encode('ascii')) for i in range(rows)]
    return body


def ordered_table(manifest, responses):
    require(isinstance(responses, dict) and set(responses) ==
            {'schema', 'design_sha256', 'outputs', 'rows'}, 'response fields')
    require(responses['schema'] == 'eonopt.responses.v1' and
            responses['design_sha256'] == manifest['design_sha256'], 'response design mismatch')
    outputs = responses['outputs']
    require(isinstance(outputs, list) and 0 < len(outputs) <= MAX_COLUMNS and
            all(isinstance(x, dict) and set(x) == {'name', 'unit'} and
                all(isinstance(x[k], str) and 0 < len(x[k].strip()) <= 256
                    for k in ('name', 'unit')) for x in outputs), 'invalid output metadata')
    require(len({x['name'] for x in outputs}) == len(outputs), 'duplicate output name')
    ids = manifest['row_ids']
    rows = responses['rows']
    require(isinstance(rows, list) and len(rows) == len(ids) and
            len(ids) * len(outputs) <= MAX_CELLS, 'response size mismatch')
    expected = set(ids)
    received = {}
    for row in rows:
        require(isinstance(row, dict) and set(row) == {'id', 'values'}, 'invalid response row')
        key, values = row['id'], row['values']
        require(isinstance(key, str) and key in expected and key not in received,
                'unknown or duplicate row id')
        require(isinstance(values, list) and len(values) == len(outputs) and
                all(map(finite, values)), 'invalid response values')
        received[key] = values
    return outputs, [received[key] for key in ids]


def replay(cli, space, manifest, responses):
    require(isinstance(manifest, dict) and manifest.get('schema') == 'eonopt.design.v1',
            'invalid design manifest')
    fresh = create_manifest(cli, space, manifest.get('method'), manifest.get('count'),
                            manifest.get('seed'), manifest.get('levels'))
    require(canonical(fresh) == canonical(manifest), 'design manifest mismatch')
    outputs, table = ordered_table(fresh, responses)
    with tempfile.TemporaryDirectory() as folder:
        snapshot = Path(folder) / 'space.txt'
        snapshot.write_bytes(space)
        values = Path(folder) / 'responses.txt'
        with values.open('w', encoding='ascii', newline='\n') as f:
            for row in table:
                f.write(' '.join(format(float(x), '.17g') for x in row) + '\n')
        args = [fresh['method'] + '-index-multi', snapshot, fresh['count'], fresh['seed']]
        if fresh['levels'] is not None:
            args.append(fresh['levels'])
        result = native(cli, [*args, values])
    require(file_digest(cli) == fresh['cli_sha256'], 'native CLI changed during replay')
    require(isinstance(result, dict) and set(result) == {'row_count', 'response_count', 'results'} and
            type(result['row_count']) is int and result['row_count'] == len(table) and
            type(result['response_count']) is int and result['response_count'] == len(outputs) and
            isinstance(result['results'], list) and len(result['results']) == len(outputs),
            'invalid native result shape')
    vector_keys = ('first', 'total') if fresh['method'] == 'sobol' else (
        'mean', 'mean_absolute', 'standard_deviation')
    keys = set(vector_keys) | ({'variance'} if fresh['method'] == 'sobol' else set())
    for item in result['results']:
        require(isinstance(item, dict) and set(item) == keys and
                all(isinstance(item[k], list) and len(item[k]) == len(fresh['parameters']) and
                    all(map(finite, item[k])) for k in vector_keys) and
                ('variance' not in item or (finite(item['variance']) and item['variance'] > 0)),
                'invalid native sensitivity result')
    return {'schema': 'eonopt.sensitivity.v1', 'design_sha256': fresh['design_sha256'],
            'responses_sha256': digest(canonical(responses)), 'parameters': fresh['parameters'],
            'method': fresh['method'], 'row_count': len(table),
            'outputs': [dict(meta, indices=indices) for meta, indices in zip(outputs, result['results'])]}


def atomic_json(path, value):
    path = Path(path)
    data = canonical(value) + b'\n'
    require(len(data) <= MAX_BYTES, 'output byte limit')
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.eonopt-')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--method', choices=('sobol', 'morris'), required=True)
    prepare.add_argument('--count', type=int, required=True)
    prepare.add_argument('--seed', type=int, required=True)
    prepare.add_argument('--levels', type=int)
    run = commands.add_parser('replay')
    run.add_argument('--manifest', type=Path, required=True)
    run.add_argument('--responses', type=Path, required=True)
    for command in (prepare, run):
        command.add_argument('--cli', type=Path, required=True)
        command.add_argument('--space', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    try:
        cli = a.cli.resolve(strict=True)
        inputs = [cli, a.space]
        if a.command == 'replay':
            inputs += [a.manifest, a.responses]
        require(all(a.output.resolve() != p.resolve() for p in inputs), 'output aliases input')
        space = bounded_read(a.space)
        if a.command == 'prepare':
            result = create_manifest(cli, space, a.method, a.count, a.seed, a.levels)
        else:
            result = replay(cli, space, parse(bounded_read(a.manifest)), parse(bounded_read(a.responses)))
        atomic_json(a.output, result)
    except (ValueError, OSError, OverflowError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
