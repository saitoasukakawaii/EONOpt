"""Transactional, unit-aware editing of an existing trusted GUI parameter configuration."""
import argparse
import copy
import math
from pathlib import Path

import gui_parameters as gp

REQUEST = 'eonopt.parameter-edit.v1'
SCHEMA = 'eonopt.parameter-edit-result.v1'
MAX_EDITS = 1024


def find(rows, label):
    gp.name(label)
    matches = [row for row in rows if row['name'] == label]
    gp.require(len(matches) == 1, 'unknown edit target: ' + label)
    return matches[0]


def change_units(row, quantity, solver_unit, unit, fields):
    """Convert unchanged values only, failing closed on excessive binary64 loss."""
    old = row['unit']
    f = gp.factor(quantity, old, unit)
    if old == unit:
        return
    before = gp.factor(quantity, old, solver_unit)
    after = gp.factor(quantity, unit, solver_unit)
    for key in fields:
        if key in row:
            value = row[key]
            converted = gp.convert(value, f)
            gp.require(math.isclose(gp.convert(value, before), gp.convert(converted, after),
                                    rel_tol=4e-15, abs_tol=0.), 'display unit loses solver precision')
            row[key] = converted
    row['unit'] = unit


def edit_parameter(row, changes):
    allowed = {'unit', 'lower', 'upper', 'initial', 'scale', 'prior'}
    gp.require(isinstance(changes, dict) and bool(changes) and set(changes) <= allowed,
               'invalid parameter changes')
    values = {'lower', 'upper', 'initial'}
    unchanged = values - set(changes)
    if 'prior' not in changes:
        unchanged |= {'prior_mean', 'prior_sd'}
    if 'unit' in changes:
        change_units(row, row['quantity'], row['solver_unit'], changes['unit'], sorted(unchanged))
    for key in values | {'scale'}:
        if key in changes:
            row[key] = changes[key]
    if 'prior' in changes:
        p = changes['prior']
        gp.require(p is None or (isinstance(p, dict) and set(p) == {'mean', 'sd'}), 'invalid prior edit')
        row.pop('prior_mean', None)
        row.pop('prior_sd', None)
        if p is not None:
            row.update(prior_mean=p['mean'], prior_sd=p['sd'])


def edit_observation(row, meta, changes):
    gp.require(isinstance(changes, dict) and bool(changes) and set(changes) <= {'unit', 'value', 'sigma'},
               'invalid observation changes')
    if 'unit' in changes:
        change_units(row, meta['quantity'], meta['solver_unit'], changes['unit'],
                     sorted({'value', 'sigma'} - set(changes)))
    for key in ('value', 'sigma'):
        if key in changes:
            row[key] = changes[key]


def apply(config, request, models=()):
    original = gp.compile_config(config, models)
    gp.require(isinstance(request, dict) and set(request) == {'schema', 'base_contract_sha256', 'edits'} and
               request['schema'] == REQUEST, 'invalid edit request')
    gp.require(request['base_contract_sha256'] == original['contract_sha256'], 'stale base contract')
    edits = request['edits']
    gp.require(isinstance(edits, list) and 0 < len(edits) <= MAX_EDITS, 'invalid edit count')
    candidate = copy.deepcopy(config)
    seen = set()
    for op in edits:
        gp.require(isinstance(op, dict), 'invalid edit operation')
        kind = op.get('kind')
        if kind in ('parameter', 'response'):
            gp.require(set(op) == {'kind', 'name', 'changes'}, 'invalid edit fields')
            row = find(candidate[kind + 's'], op['name'])
            target = (kind, row['name'])
        elif kind == 'observation':
            gp.require(set(op) == {'kind', 'group', 'name', 'changes'}, 'invalid observation edit fields')
            group = find(candidate.get('observations', []), op['group'])
            row = find(group['responses'], op['name'])
            target = (kind, group['name'], row['name'])
        else:
            raise ValueError('unknown edit kind')
        gp.require(target not in seen, 'duplicate edit target')
        seen.add(target)
        changes = op['changes']
        if kind == 'parameter':
            edit_parameter(row, changes)
        elif kind == 'response':
            gp.require(isinstance(changes, dict) and set(changes) == {'unit'}, 'invalid response changes')
            gp.factor(row['quantity'], changes['unit'], row['solver_unit'])
            row['unit'] = changes['unit']
        else:
            edit_observation(row, find(candidate['responses'], row['name']), changes)
    # No output or source mutation occurs before the complete final configuration validates.
    contract = gp.compile_config(candidate, models)
    body = {'schema': SCHEMA, 'base_contract_sha256': original['contract_sha256'],
            'request_sha256': gp.digest(request), 'config': candidate, 'contract': contract,
            'scope': 'validated draft only; no model execution or runtime unit verification'}
    result = dict(body, edit_sha256=gp.digest(body))
    gp.require(len(gp.canonical(result))+1 <= gp.MAX_BYTES, 'edit result byte limit')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('preview', 'apply', 'verify'):
        p = sub.add_parser(command)
        p.add_argument('--config', type=Path, required=True)
        p.add_argument('--request', type=Path, required=True)
        p.add_argument('--model-spec', type=Path, action='append', default=[])
        if command != 'preview':
            p.add_argument('--result', type=Path, required=True)
    a = parser.parse_args()
    try:
        gp.require(len(a.model_spec) <= 64, 'model specification count limit')
        if a.command != 'preview':
            inputs = [a.config, a.request, *a.model_spec]
            gp.require(a.result.resolve() not in {p.resolve() for p in inputs}, 'result aliases input')
        result = apply(gp.read(a.config), gp.read(a.request), [gp.read(p) for p in a.model_spec])
        if a.command == 'preview':
            print(gp.canonical(result).decode('ascii'))
            return
        if a.command == 'apply':
            gp.publish(a.result, result)
        else:
            gp.require(gp.canonical(gp.read(a.result)) == gp.canonical(result), 'edit result does not match recomputation')
        print(result['edit_sha256'])
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
