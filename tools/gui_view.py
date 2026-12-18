"""Unified read-only GUI envelope for independently audited EONOpt views."""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

REQUEST = 'eonopt.gui-view-request.v1'
SCHEMA = 'eonopt.gui-view.v1'
REQUEST_LIMIT = 1024 * 1024
VIEW_LIMIT = 64 * 1024 * 1024
PROVIDERS = {
    'profile-likelihood': ('profile_likelihood', 'eonopt.profile-likelihood.v1'),
    'profile-regions': ('profile_regions', 'eonopt.profile-regions.v1'),
    'profile-sweep': ('profile_sweep', 'eonopt.profile-sweep.v1'),
    'profile-design': ('profile_design', 'eonopt.profile-design.v1'),
    'inverse-workbench': ('inverse_workbench', 'eonopt.inverse-workbench.v1'),
    'inverse-task': ('inverse_task_view', 'eonopt.inverse-task-view.v1'),
    'archived-inverse': ('archived_inverse_view', 'eonopt.archived-inverse-view.v1'),
    'native-periodic': ('native_periodic_task', 'eonopt.native-periodic-view.v1'),
    'sensitivity': ('sensitivity_view', 'eonopt.sensitivity-view.v1'),
    'sensitivity-workbench': ('sensitivity_workbench', 'eonopt.sensitivity-workbench.v1'),
    'joint-periodic': ('joint_periodic_view', 'eonopt.joint-periodic-view.v1'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path, limit):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), 'duplicate JSON key')
        return result
    def invalid(value):
        raise ValueError('invalid JSON constant: ' + value)
    with Path(path).open('rb') as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, 'JSON byte limit')
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def capabilities():
    return {'request_schema': REQUEST, 'view_schema': SCHEMA,
            'providers': [{'kind': kind, 'payload_schema': schema,
                           'module_discoverable': importlib.util.find_spec(module) is not None}
                          for kind, (module, schema) in PROVIDERS.items()]}


def provider(kind):
    module = PROVIDERS[kind][0]
    require(importlib.util.find_spec(module) is not None,
            'view provider unavailable: ' + kind)
    return importlib.import_module(module)


def resolve_request(request_path, output, *, sensitivity_only=False):
    request_path = Path(request_path).resolve(strict=True)
    spec = read(request_path, REQUEST_LIMIT)
    require(isinstance(spec, dict) and set(spec) == {'schema', 'kind', 'evidence'} and
            spec['schema'] == REQUEST and isinstance(spec['kind'], str) and
            spec['kind'] in PROVIDERS and isinstance(spec['evidence'], dict), 'invalid view request')
    kind, evidence = spec['kind'], spec['evidence']
    require(not sensitivity_only or kind == 'sensitivity', 'expected a sensitivity child request')
    out = Path(output).resolve()
    require(out != request_path, 'output aliases request')

    def path(value, directory=False):
        require(isinstance(value, str) and bool(value) and '\x00' not in value, 'invalid evidence path')
        p = (request_path.parent / value).resolve(strict=True)
        require(p.is_dir() if directory else p.is_file(), 'incorrect evidence path type')
        require(p != out and (not directory or p not in out.parents), 'output inside or aliases evidence')
        return p

    if kind == 'sensitivity-workbench':
        require(evidence and set(evidence) <= {'sobol', 'morris'}, 'invalid workbench methods')
        return kind, {method: resolve_request(path(child), output, sensitivity_only=True)[1]
                      for method, child in evidence.items()}
    if kind == 'inverse-workbench' and set(evidence) == {'root'}:
        return kind, {'root': path(evidence['root'], True)}
    if kind == 'profile-design':
        fields = {'root', 'cutoff', 'max_model_callbacks'}
        require(fields <= set(evidence) <= fields | {'axes', 'axis_points'} and
                ('axes' not in evidence or isinstance(evidence['axes'], list)),
                'invalid profile design evidence fields')
        return kind, dict(evidence, root=path(evidence['root'], True))
    if kind in ('profile-sweep', 'profile-regions'):
        fields = {'root', 'cutoffs'} if kind == 'profile-sweep' else {'root'}
        require(set(evidence) == fields, 'invalid profile evidence fields')
        root = path(evidence['root'], True)
        if (root/'refinement.json').exists():
            spec = read(root/'refinement.json', VIEW_LIMIT)
            path(spec['parent'], True)
            for stage in spec.get('history', []):
                path(stage['root'], True)
        return kind, dict(evidence, root=root)
    if kind in ('inverse-task','native-periodic','profile-likelihood'):
        require(set(evidence) == {'root'}, 'invalid inverse evidence fields')
        return kind, {'root': path(evidence['root'], True)}
    if kind in ('archived-inverse', 'inverse-workbench'):
        require(set(evidence)=={'root','problem','specs'} and isinstance(evidence['specs'],dict)
                and 1<=len(evidence['specs'])<=64,'invalid archived inverse evidence fields')
        return kind, {'root':path(evidence['root'],True),'problem':path(evidence['problem']),
                      'specs':{name:path(value) for name,value in evidence['specs'].items()}}
    if kind == 'joint-periodic':
        require(set(evidence) == {'summary', 'rows'}, 'invalid joint evidence fields')
        return kind, {k: path(evidence[k]) for k in ('summary', 'rows')}
    needed = {'space', 'manifest', 'plan', 'receipt'}
    require(needed <= set(evidence) <= needed | {'sampling', 'shards', 'shards_dir'},
            'invalid sensitivity evidence fields')
    explicit = evidence.get('shards', [])
    require(isinstance(explicit, list) and len(explicit) <= 100000 and
            (bool(explicit) or 'shards_dir' in evidence), 'missing or invalid shards')
    args = {k: path(evidence[k]) for k in sorted(needed)}
    args['sampling'] = path(evidence['sampling']) if 'sampling' in evidence else None
    args['shards'] = [path(x) for x in explicit]
    args['shards_dir'] = path(evidence['shards_dir'], True) if 'shards_dir' in evidence else None
    return kind, args


def audit_payload(kind, args):
    module = provider(kind)
    if kind == 'sensitivity-workbench':
        return module.build({method: audit_payload('sensitivity', child)
                             for method, child in args.items()})
    if kind in ('inverse-task','native-periodic','profile-likelihood','profile-regions'):
        return module.build(args['root'])
    if kind in ('archived-inverse', 'inverse-workbench', 'profile-sweep', 'profile-design'):
        return module.build(**args)
    if kind == 'joint-periodic':
        return module.build(module.audit.bounded(args['summary']), module.audit.bounded(args['rows']))
    paths = module.delivery.shard_paths(args['shards'], args['shards_dir'])
    sample = None if args['sampling'] is None else module.collection.read_json(args['sampling'])
    require(args['sampling'] is None or isinstance(sample, dict), 'invalid sampling report')
    return module.build(module.dr.bounded_read(args['space']), module.collection.read_json(args['manifest']),
                        module.collection.read_json(args['plan']), module.collection.read_shards(paths),
                        module.collection.read_json(args['receipt']), sample)


def envelope(kind, payload):
    require(kind in PROVIDERS and isinstance(payload, dict) and
            payload.get('schema') == PROVIDERS[kind][1], 'provider schema mismatch')
    require(isinstance(payload.get('qualification'), str) and bool(payload['qualification']) and
            isinstance(payload.get('scope'), str) and bool(payload['scope']), 'missing provider scope')
    require(payload.get('view_sha256') == digest({k: v for k, v in payload.items() if k != 'view_sha256'}),
            'provider digest mismatch')
    body = {'schema': SCHEMA, 'kind': kind, 'payload_schema': payload['schema'],
            'qualification': payload['qualification'], 'payload': payload}
    result = dict(body, envelope_sha256=digest(body))
    require(len(canonical(result)) + 1 <= VIEW_LIMIT, 'view byte limit')
    return result


def build(request, output):
    kind, args = resolve_request(request, output)
    return envelope(kind, audit_payload(kind, args))


def publish(path, value):
    publish_bytes(path, canonical(value) + b'\n')


def publish_bytes(path, data):
    require(len(data) <= VIEW_LIMIT, 'view byte limit')
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix='.gui-view-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)  # no clobber, even for an existing symlink
    finally:
        os.unlink(tmp)


def verify(request, path):
    result = build(request, path)
    require(canonical(read(path, VIEW_LIMIT)) == canonical(result), 'envelope does not match recomputed evidence')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('capabilities')
    for command in ('build', 'verify'):
        p = sub.add_parser(command)
        p.add_argument('--request', type=Path, required=True)
        p.add_argument('--view', type=Path, required=True)
    a = parser.parse_args()
    try:
        if a.command == 'capabilities':
            print(canonical(capabilities()).decode('ascii'))
            return
        if a.command == 'build':
            result = build(a.request, a.view)
            publish(a.view, result)
        else:
            result = verify(a.request, a.view)
        print(result['envelope_sha256'])
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
