"""Compile explicit global-to-local physical parameter maps for joint experiments.

This is declarative metadata, not a joint solver or an executable plan.
"""
import argparse
from pathlib import Path
import gui_parameters as gp
import gui_inverse_plan as planner

REQUEST = 'eonopt.joint-model-map-request.v1'
SCHEMA = 'eonopt.joint-model-map.v1'


def compile_map(request, directory):
    gp.require(isinstance(request, dict) and set(request) == {
        'schema', 'global_config', 'experiments'} and request['schema'] == REQUEST,
        'invalid joint map request')
    cfg = request['global_config']
    gp.require(isinstance(cfg, dict) and set(cfg) == {'schema', 'parameters', 'responses'},
               'global config must not contain experiment observations')
    global_contract = gp.compile_config(cfg)
    parameters = {r['name']: r for r in global_contract['parameters']}
    responses = {r['name']: r for r in global_contract['responses']}
    experiments = request['experiments']
    gp.require(isinstance(experiments, list) and 2 <= len(experiments) <= 64,
               'invalid experiment count')
    seen, paths, identities, trained = set(), set(), set(), set()
    compiled = []
    for ex in experiments:
        gp.require(isinstance(ex, dict) and set(ex) == {
            'name', 'model_id', 'role', 'spec', 'spec_sha256', 'parameters', 'responses'},
            'invalid experiment mapping')
        name, model_id = gp.name(ex['name']), gp.name(ex['model_id'])
        gp.require(name not in seen and ex['role'] in ('train', 'holdout'), 'invalid experiment identity')
        seen.add(name)
        rel = ex['spec']
        gp.require(isinstance(rel, str) and bool(rel) and '\x00' not in rel, 'invalid model path')
        path = (Path(directory)/rel).resolve(strict=True)
        gp.require(path.is_file() and path not in paths, 'duplicate model spec path')
        paths.add(path)
        spec = planner.spec_snapshot(path, ex['spec_sha256'])
        ident = (spec['identity']['configuration_id'], spec['identity']['data_id'])
        gp.require(ident not in identities, 'duplicate experiment identity')
        identities.add(ident)
        pnames, rnames = gp.layout(ex['parameters'], 256), gp.layout(ex['responses'], 256)
        gp.require(spec.get('parameters') == pnames and spec.get('responses') == rnames,
                   'local model layout mismatch')
        local_params, local_responses, used = [], [], set()
        for row in ex['parameters']:
            gp.require(set(row) == {'name', 'global', 'unit'} and
                       isinstance(row['global'], str) and row['global'] in parameters and
                       row['global'] not in used, 'invalid or duplicate global parameter mapping')
            key = row['global']
            used.add(key)
            source = parameters[key]
            factor = gp.factor(source['quantity'], source['solver_unit'], row['unit'])
            vals = {k: gp.convert(v, factor) for k,v in source['solver_values'].items()}
            gp.bounds(vals['lower'], vals['upper'], vals['initial'], source['scale'])
            if 'prior_sd' in vals:
                gp.require(vals['prior_sd'] > 0 and vals['lower'] <= vals['prior_mean'] <= vals['upper'],
                           'invalid mapped prior')
            local_params.append({'name': row['name'], 'global': key, 'unit': row['unit'],
                                 'global_solver_to_local': factor, 'scale': source['scale'], 'values': vals})
        if ex['role'] == 'train':
            trained.update(used)
        used = set()
        for row in ex['responses']:
            gp.require(set(row) == {'name', 'global', 'unit', 'observation_unit', 'value', 'sigma'} and
                       isinstance(row['global'], str) and row['global'] in responses and
                       row['global'] not in used, 'invalid or duplicate global response mapping')
            key = row['global']
            used.add(key)
            source = responses[key]
            factor = gp.factor(source['quantity'], row['observation_unit'], row['unit'])
            to_global = gp.factor(source['quantity'], row['unit'], source['solver_unit'])
            value, sigma = gp.convert(row['value'], factor), gp.convert(row['sigma'], factor)
            gp.require(sigma > 0, 'nonpositive mapped sigma')
            local_responses.append({'name': row['name'], 'global': key, 'unit': row['unit'],
                                    'local_to_global_solver': to_global, 'observed': value, 'sigma': sigma})
        compiled.append({'name': name, 'model_id': model_id, 'role': ex['role'],
                         'spec_sha256': ex['spec_sha256'], 'parameters': local_params,
                         'responses': local_responses})
    gp.require({ex['role'] for ex in compiled} == {'train','holdout'}, 'training and holdout required')
    gp.require(trained == set(parameters), 'global parameter absent from training experiments')
    body = {'schema': SCHEMA, 'request_sha256': gp.digest(request),
            'global_contract': global_contract, 'experiments': compiled,
            'scope': 'declared local physical units and ordered mappings; no runtime validation, joint execution or statistical identifiability claim'}
    result = dict(body, map_sha256=gp.digest(body))
    gp.require(len(gp.canonical(result))+1 <= gp.MAX_BYTES, 'joint map byte limit')
    return result


def from_files(request, output):
    request = Path(request).resolve(strict=True)
    output = Path(output).resolve()
    raw = gp.read(request)
    result = compile_map(raw, request.parent)
    sources = {request} | {(request.parent / ex['spec']).resolve() for ex in raw['experiments']}
    gp.require(output not in sources, 'output aliases joint map input')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('build','verify'):
        p = sub.add_parser(command)
        p.add_argument('--request', type=Path, required=True)
        p.add_argument('--map', type=Path, required=True)
    a = parser.parse_args()
    try:
        result = from_files(a.request, a.map)
        if a.command == 'build':
            gp.publish(a.map, result)
        else:
            gp.require(gp.canonical(gp.read(a.map)) == gp.canonical(result), 'joint map mismatch')
        print(result['map_sha256'])
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
