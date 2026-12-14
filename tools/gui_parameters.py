"""Compile a declarative GUI parameter/response contract without model execution."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

CONFIG = 'eonopt.parameter-config.v1'
SCHEMA = 'eonopt.parameter-contract.v1'
MAX_BYTES = 4 * 1024 * 1024
# Versioned numerical convention, not a general unit-expression parser.
MMHG = 133.322
UNITS = {
    'dimensionless': {'1': 1., '%': .01},
    'pressure': {'Pa': 1., 'kPa': 1000., 'mmHg': MMHG},
    'volume': {'m^3': 1., 'L': 1e-3, 'mL': 1e-6},
    'flow': {'m^3/s': 1., 'L/min': 1e-3/60, 'mL/s': 1e-6, 'mL/min': 1e-6/60},
    'resistance': {'Pa*s/m^3': 1., 'mmHg*s/mL': MMHG/1e-6, 'mmHg*min/L': MMHG*60/1e-3},
    'compliance': {'m^3/Pa': 1., 'mL/mmHg': 1e-6/MMHG},
    'elastance': {'Pa/m^3': 1., 'mmHg/mL': MMHG/1e-6},
    'inertance': {'Pa*s^2/m^3': 1., 'mmHg*s^2/mL': MMHG/1e-6},
    'time': {'s': 1., 'ms': .001, 'min': 60.},
    'frequency': {'Hz': 1., '1/s': 1., 'bpm': 1/60},
    'length': {'m': 1., 'cm': .01, 'mm': .001},
    'area': {'m^2': 1., 'cm^2': 1e-4, 'mm^2': 1e-6},
    'viscosity': {'Pa*s': 1., 'mPa*s': .001, 'cP': .001},
    'density': {'kg/m^3': 1., 'g/mL': 1000.},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), 'duplicate JSON key')
        return result
    def invalid(value):
        raise ValueError('invalid JSON constant: ' + value)
    with Path(path).open('rb') as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES, 'input byte limit')
    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def numeric(x):
    require(type(x) in (int, float), 'invalid numeric value')
    try:
        y = float(x)
    except OverflowError as exc:
        raise ValueError('nonfinite numeric value') from exc
    require(math.isfinite(y), 'nonfinite numeric value')
    return y


def name(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.:-]{0,127}', value), 'invalid name')
    return value


def factor(quantity, source, target):
    require(isinstance(quantity, str) and quantity in UNITS, 'unknown quantity')
    units = UNITS[quantity]
    require(isinstance(source, str) and isinstance(target, str) and source in units and target in units,
            'unknown or dimensionally incompatible unit')
    return units[source]/units[target]


def convert(value, multiplier):
    x = numeric(value)
    y = x * multiplier
    require(math.isfinite(y) and (x == 0 or y != 0), 'unit conversion overflow or underflow')
    return y


def layout(rows, limit):
    require(isinstance(rows, list) and 0 < len(rows) <= limit, 'invalid layout size')
    require(all(isinstance(r, dict) and 'name' in r for r in rows), 'invalid layout row')
    names = [name(r['name']) for r in rows]
    require(len(set(names)) == len(names), 'duplicate name')
    return names


def bounds(lo, hi, initial, scale):
    require(lo < hi and lo <= initial <= hi, 'invalid bounds or initial point')
    require(scale in ('linear', 'log'), 'unknown parameter scale')
    if scale == 'linear':
        require(math.isfinite(hi-lo), 'unrepresentable linear width')
    else:
        require(lo > 0 and math.log(hi) > math.log(lo), 'invalid log bounds')


def compile_config(config, models=()):
    required = {'schema', 'parameters', 'responses'}
    require(isinstance(config, dict) and required <= set(config) <= required | {'observations'} and
            config['schema'] == CONFIG, 'invalid parameter configuration')
    names = layout(config['parameters'], 256)
    outputs = layout(config['responses'], 256)
    unit_fields = {'name', 'quantity', 'unit', 'solver_unit'}
    parameter_fields = unit_fields | {'lower', 'upper', 'initial', 'scale'}
    parameters, responses, lines = [], [], []
    for row in config['parameters']:
        fields = set(row)
        require(fields == parameter_fields or fields == parameter_fields | {'prior_mean', 'prior_sd'},
                'invalid parameter fields')
        f = factor(row['quantity'], row['unit'], row['solver_unit'])
        lo, hi, initial = (numeric(row[k]) for k in ('lower', 'upper', 'initial'))
        bounds(lo, hi, initial, row['scale'])
        solver = {k: convert(row[k], f) for k in ('lower', 'upper', 'initial')}
        bounds(solver['lower'], solver['upper'], solver['initial'], row['scale'])
        if 'prior_mean' in row:
            mean, sd = numeric(row['prior_mean']), numeric(row['prior_sd'])
            require(lo <= mean <= hi and sd > 0, 'invalid physical Gaussian prior')
            solver.update(prior_mean=convert(mean, f), prior_sd=convert(sd, f))
            require(solver['lower'] <= solver['prior_mean'] <= solver['upper'] and solver['prior_sd'] > 0,
                    'invalid converted prior')
        parameters.append(dict(row, solver_values=solver, display_to_solver=f))
        lines.append('{} {:.17g} {:.17g} {}\n'.format(row['name'], solver['lower'], solver['upper'], row['scale']))
    for row in config['responses']:
        require(set(row) == unit_fields, 'invalid response fields')
        f = factor(row['quantity'], row['unit'], row['solver_unit'])
        responses.append(dict(row, display_to_solver=f))
    checks = []
    require(len(models) <= 64, 'model specification count limit')
    for model in models:
        require(isinstance(model, dict) and model.get('parameters') == names and model.get('responses') == outputs,
                'model parameter or response order mismatch')
        checks.append(digest(model))
    experiments = config.get('observations', [])
    require(isinstance(experiments, list) and len(experiments) <= 64, 'invalid observation groups')
    if experiments:
        layout(experiments, 64)
    observations = []
    for ex in experiments:
        require(set(ex) == {'name', 'role', 'responses'} and ex['role'] in ('train', 'holdout'),
                'invalid observation group')
        rows = ex['responses']
        require(layout(rows, 256) == outputs, 'observation response order mismatch')
        values, sigmas = [], []
        for r, meta in zip(rows, responses):
            require(set(r) == {'name', 'unit', 'value', 'sigma'}, 'invalid observation fields')
            f = factor(meta['quantity'], r['unit'], meta['solver_unit'])
            require(numeric(r['sigma']) > 0, 'nonpositive observation sigma')
            values.append(convert(r['value'], f))
            sigmas.append(convert(r['sigma'], f))
        observations.append({'name': ex['name'], 'role': ex['role'], 'observed': values, 'sigma': sigmas})
    space = ''.join(lines)
    # The old inverse workbench is linear-coordinate only and requires physical priors.
    legacy = None
    if len(parameters) <= 32 and all(p['scale'] == 'linear' and 'prior_sd' in p for p in parameters):
        legacy = [dict(name=p['name'], **p['solver_values']) for p in parameters]
    body = {'schema': SCHEMA, 'config_sha256': digest(config), 'unit_convention': 'cardio-v1:mmHg=133.322Pa',
            'parameters': parameters, 'responses': responses, 'space_text': space,
            'space_sha256': hashlib.sha256(space.encode('ascii')).hexdigest(),
            'collection_outputs': [{'name': r['name'], 'unit': r['solver_unit']} for r in responses],
            'observations': observations, 'legacy_inverse_parameters': legacy,
            'model_layout_sha256': checks,
            'scope': 'declared units and ordered layouts only; model units and physical correctness not independently verified'}
    result = dict(body, contract_sha256=digest(body))
    require(len(canonical(result))+1 <= MAX_BYTES, 'contract byte limit')
    return result


def publish(path, value):
    data = canonical(value)+b'\n'
    require(len(data) <= MAX_BYTES, 'contract byte limit')
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix='.parameter-contract-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('units')
    for command in ('compile', 'verify'):
        p = sub.add_parser(command)
        p.add_argument('--config', type=Path, required=True)
        p.add_argument('--model-spec', type=Path, action='append', default=[])
        p.add_argument('--contract', type=Path, required=True)
    a = parser.parse_args()
    try:
        if a.command == 'units':
            print(canonical({'unit_convention': 'cardio-v1:mmHg=133.322Pa', 'to_si': UNITS}).decode('ascii'))
            return
        require(len(a.model_spec) <= 64, 'model specification count limit')
        require(a.contract.resolve() not in {p.resolve() for p in [a.config, *a.model_spec]}, 'contract aliases input')
        result = compile_config(read(a.config), [read(p) for p in a.model_spec])
        if a.command == 'compile':
            publish(a.contract, result)
        else:
            require(canonical(read(a.contract)) == canonical(result), 'contract does not match recomputed configuration')
        print(result['contract_sha256'])
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
