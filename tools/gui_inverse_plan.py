"""Assemble a schema-1 inverse problem from trusted GUI parameter configuration."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import gui_parameters as gp

REQUEST = 'eonopt.inverse-plan-request.v1'
SCHEMA = 'eonopt.inverse-plan.v1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bounded(path):
    with Path(path).open('rb') as stream:
        data = stream.read(gp.MAX_BYTES + 1)
    gp.require(len(data) <= gp.MAX_BYTES, 'input byte limit')
    return data


def spec_snapshot(path, expected):
    gp.require(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected),
               'invalid model spec digest')
    raw = bounded(path)
    gp.require(sha(raw) == expected, 'model spec bytes changed')

    def unique(pairs):
        result = dict(pairs)
        gp.require(len(result) == len(pairs), 'duplicate JSON key')
        return result

    def invalid(value):
        raise ValueError('invalid JSON constant: ' + value)

    model = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)
    gp.require(isinstance(model, dict) and model.get('deterministic') is True,
               'deterministic model spec required')
    identity = model.get('identity')
    required = ('solver_revision', 'configuration_id', 'data_id', 'environment_id', 'seed')
    gp.require(isinstance(identity, dict) and all(k in identity and identity[k] not in (None, '')
                                                for k in required), 'missing model identity')
    # The two experiment identifiers must be explicit, comparable strings.
    for key in ('configuration_id', 'data_id'):
        gp.require(isinstance(identity[key], str) and bool(identity[key].strip()), 'invalid experiment identity')
    gp.require(isinstance(model.get('command'), list) and bool(model['command']) and
               all(isinstance(a, str) and '\x00' not in a for a in model['command']) and
               bool(model['command'][0]), 'invalid model command metadata')
    return model


def options(value):
    gp.require(isinstance(value, dict) and set(value) == {'budget', 'iterations', 'fd_step', 'gradient_tolerance'},
               'invalid inverse options')
    gp.require(type(value['budget']) is int and 1 <= value['budget'] <= 100000 and
               type(value['iterations']) is int and 1 <= value['iterations'] <= 1000 and
               0 < gp.numeric(value['fd_step']) < .1 and 0 < gp.numeric(value['gradient_tolerance']) < 1,
               'invalid inverse limits')
    return dict(value)


def assemble(config, request, request_dir):
    gp.require(isinstance(request, dict) and set(request) == {
        'schema', 'base_contract_sha256', 'bindings', 'options', 'max_model_callbacks'} and
        request['schema'] == REQUEST, 'invalid inverse plan request')
    # Validate the declared layout before resolving any external spec.
    initial = gp.compile_config(config)
    obs = initial['observations']
    gp.require(2 <= len(obs) <= 64 and {e['role'] for e in obs} == {'train', 'holdout'},
               'training and held-out observations required')
    gp.require(initial['legacy_inverse_parameters'] is not None,
               'legacy inverse requires at most 32 linear parameters with physical priors')
    names = [e['name'] for e in obs]
    bindings = request['bindings']
    gp.require(isinstance(bindings, list) and len(bindings) == len(names), 'invalid binding count')
    by_name = {}
    for b in bindings:
        gp.require(isinstance(b, dict) and set(b) == {'name', 'spec', 'spec_sha256'}, 'invalid binding fields')
        name = gp.name(b['name'])
        gp.require(name in names and name not in by_name, 'missing, foreign or duplicate binding')
        gp.require(isinstance(b['spec'], str) and bool(b['spec']) and '\x00' not in b['spec'], 'invalid spec path')
        by_name[name] = b
    opts = options(request['options'])
    cap = request['max_model_callbacks']
    gp.require(type(cap) is int and cap > 0, 'invalid model callback cap')
    n = len(initial['legacy_inverse_parameters'])
    train = sum(e['role'] == 'train' for e in obs)
    holdout = len(obs) - train
    bound = (opts['budget'] + 2 + 2 * n) * train + 2 * holdout
    gp.require(bound <= cap, 'declared model callback cap exceeded')
    models, paths, identities, sources = [], set(), set(), []
    experiments = []
    for e in obs:
        b = by_name[e['name']]
        path = (Path(request_dir) / b['spec']).resolve(strict=True)
        gp.require(path.is_file() and path not in paths, 'duplicate or invalid model spec path')
        model = spec_snapshot(path, b['spec_sha256'])
        identity = (model['identity']['configuration_id'], model['identity']['data_id'])
        gp.require(identity not in identities, 'duplicate experiment identity')
        paths.add(path)
        identities.add(identity)
        models.append(model)
        sources.append({'name': e['name'], 'role': e['role'], 'spec_sha256': b['spec_sha256']})
        experiments.append(dict(e, spec=str(path)))
    compiled = gp.compile_config(config, models)
    gp.require(compiled['contract_sha256'] == request['base_contract_sha256'], 'stale base contract or model layout')
    problem = {'schema': 1, 'parameters': compiled['legacy_inverse_parameters'],
               'experiments': experiments, 'options': opts}
    data = gp.canonical(problem) + b'\n'
    gp.require(len(data) <= gp.MAX_BYTES, 'problem byte limit')
    body = {'schema': SCHEMA, 'contract_sha256': compiled['contract_sha256'],
            'request_sha256': gp.digest(request), 'problem_sha256': sha(data), 'problem': problem,
            'bindings': sources, 'max_declared_model_callbacks': bound, 'max_model_callbacks': cap,
            'scope': 'trusted local schema-1 full-trajectory finite differences; declared per-attempt callback bound; no execution or runtime unit verification'}
    result = dict(body, plan_sha256=gp.digest(body))
    gp.require(len(gp.canonical(result))+1 <= gp.MAX_BYTES, 'plan byte limit')
    return result


def from_files(config, request):
    request = Path(request).resolve(strict=True)
    return assemble(gp.read(config), gp.read(request), request.parent)


def check_destination(config, request, path, plan):
    sources = [Path(config), Path(request)] + [Path(e['spec']) for e in plan['problem']['experiments']]
    gp.require(Path(path).resolve() not in {p.resolve() for p in sources}, 'problem aliases input')


def verify_problem(path, plan):
    gp.require(bounded(path) == gp.canonical(plan['problem']) + b'\n', 'problem differs from recomputed plan')


def prepare_bound(config, request, problem, root, expected_plan_sha256, *, max_total_model_callbacks=None):
    """Prepare only the exact approved plan; never dispatch a model."""
    import inverse_task as task
    plan = from_files(config, request)
    gp.require(isinstance(expected_plan_sha256, str) and
               expected_plan_sha256 == plan['plan_sha256'], 'approved plan digest mismatch')
    check_destination(config, request, problem, plan)
    verify_problem(problem, plan)
    binding = {'schema': 'eonopt.inverse-plan-binding.v1',
               **{k: plan[k] for k in ('plan_sha256', 'contract_sha256', 'request_sha256',
                                       'problem_sha256', 'max_model_callbacks',
                                       'max_declared_model_callbacks')},
               'specs': {x['name']: x['spec_sha256'] for x in plan['bindings']}}
    # The controller compares the binding against the very snapshot it
    # persists, before creating a task directory; no second prepare call.
    return task.prepare(problem, root, plan_binding=binding,
                        max_total_model_callbacks=max_total_model_callbacks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('preview', 'build', 'verify', 'prepare'):
        p = sub.add_parser(command)
        p.add_argument('--config', type=Path, required=True)
        p.add_argument('--request', type=Path, required=True)
        if command != 'preview':
            p.add_argument('--problem', type=Path, required=True)
        if command == 'prepare':
            p.add_argument('--root', type=Path, required=True)
            p.add_argument('--expected-plan-sha256', required=True)
            p.add_argument('--max-total-model-callbacks', type=int)
    a = parser.parse_args()
    try:
        if a.command == 'prepare':
            task = prepare_bound(a.config, a.request, a.problem, a.root, a.expected_plan_sha256,
                                 max_total_model_callbacks=a.max_total_model_callbacks)
            print(gp.canonical(task).decode('ascii'))
            return
        plan = from_files(a.config, a.request)
        if a.command != 'preview':
            check_destination(a.config, a.request, a.problem, plan)
            if a.command == 'build':
                gp.publish(a.problem, plan['problem'])
            else:
                verify_problem(a.problem, plan)
        print(gp.canonical(plan).decode('ascii'))
    except (ValueError, OSError, OverflowError, RecursionError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
