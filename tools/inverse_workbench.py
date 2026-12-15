"""Read-only diagnostics for live and relocated schema-1 inverse tasks."""
import math

import gui_view as gui
import inverse_task as task
import inverse_task_view as view

SCHEMA = 'eonopt.inverse-workbench.v1'
Z95 = 1.959963984540054
require = gui.require


def bound(path, digest):
    require(task.sha(path) == digest, 'workbench evidence hash mismatch')
    value = task.read(path)
    require(task.sha(path) == digest, 'workbench evidence changed during read')
    return value


def history(report, parameters, training):
    """Cross-check reported accepted points against ordered training callbacks."""
    calibration = report['calibration']
    records = [r for r in report['evaluation_receipts'] if r['purpose'] == 'optimization']
    names = [e['name'] for e in training]
    width = len(names)
    require(width and records and len(records) % width == 0, 'incomplete optimization receipts')
    callbacks = []
    for start in range(0, len(records), width):
        group = records[start:start + width]
        x = group[0]['parameters']
        require([r['experiment'] for r in group] == names and
                all(r['parameters'] == x for r in group), 'training callback layout mismatch')
        data = math.fsum(r['objective'] for r in group)
        prior = .5 * math.fsum(((v-p['prior_mean']) / p['prior_sd'])**2
                                for v, p in zip(x, parameters))
        callbacks.append({'callback': len(callbacks)+1, 'parameters': x,
                          'data_objective': data, 'prior_objective': prior,
                          'objective': data + prior})
    require(type(calibration['evaluations']) is int and len(callbacks) == calibration['evaluations'],
            'optimization evaluation count mismatch')
    require(all(math.isclose(v, p['initial'], rel_tol=2e-14,
                             abs_tol=2e-14*(p['upper']-p['lower']))
                for v, p in zip(callbacks[0]['parameters'], parameters)),
            'optimization initial point mismatch')
    accepted = []
    cursor = 1
    last = callbacks[0]
    for i, step in enumerate(calibration['trace'], 1):
        x = view.vector(step['parameters'], len(parameters))
        require(type(step['iteration']) is int and step['iteration'] == i and
                view.finite(step['objective']), 'invalid optimization iteration')
        while cursor < len(callbacks) and callbacks[cursor]['parameters'] != x:
            cursor += 1
        require(cursor < len(callbacks), 'accepted point missing ordered training receipts')
        point = callbacks[cursor]
        require(math.isclose(point['objective'], step['objective'], rel_tol=2e-8, abs_tol=1e-12),
                'accepted objective mismatch')
        require(point['objective'] <= last['objective'] or math.isclose(
            point['objective'], last['objective'], rel_tol=2e-8, abs_tol=1e-12),
            'increasing accepted objective')
        accepted.append(dict(point, reported_iteration=i))
        cursor += 1
        last = point
    require(last['parameters'] == calibration['parameters'] and math.isclose(
        last['objective'], calibration['objective'], rel_tol=2e-8, abs_tol=1e-12),
        'optimization history endpoint mismatch')
    return {'initial': callbacks[0], 'accepted': accepted, 'training_callbacks': len(callbacks),
            'scope': 'Reported steps matched to ordered receipts. Acceptance decisions are not replayed.'}


def residual_summary(experiments):
    result = {}
    for phase in ('initial', 'final'):
        rows = [(e['name'], r['name'], r[phase + '_weighted_residual'])
                for e in experiments for r in e['responses']]
        name, label, worst = max(rows, key=lambda item: abs(item[2]))
        result[phase] = {'count': len(rows),
                         'weighted_rmse': math.sqrt(math.fsum(v*v for _, _, v in rows)/len(rows)),
                         'mean_weighted_residual': math.fsum(v for _, _, v in rows)/len(rows),
                         'largest_absolute': {'experiment': name, 'response': label,
                                              'weighted_residual': worst}}
    return result


def diagnostics(payload, report, audit):
    params = payload['parameters']
    n = len(params)
    rank = audit['data_rank']
    require(0 <= rank <= n and rank == payload['completion']['data_rank'], 'data rank mismatch')
    columns = report['physical_weighted_sensitivity_columns']
    require(len(columns) == n, 'sensitivity column count mismatch')
    rows = []
    for p, column in zip(params, columns):
        center, sd = p['recovered'], p['local_sd']
        lo, hi = center - Z95*sd, center + Z95*sd
        rows.append(dict(p, local_gaussian_95=[lo, hi],
                         extends_past_bounds=lo < p['lower'] or hi > p['upper'],
                         sd_over_prior_sd=sd/p['prior_sd'],
                         scaled_data_column_norm=math.hypot(*column)*(p['upper']-p['lower'])))
    local = payload['local_uncertainty']
    pairs = [{'left': params[i]['name'], 'right': params[j]['name'],
              'correlation': local['correlation'][i][j]}
             for i in range(n) for j in range(i+1, n)]
    pairs.sort(key=lambda pair: -abs(pair['correlation']))
    groups = payload['experiments']
    active = [p['name'] for p in params if p['bound'] != 'interior']
    warnings = []
    if rank < n:
        warnings.append('data_rank_deficient')
    if not payload['completion']['stationary']:
        warnings.append('stationarity_not_confirmed')
    if active:
        warnings.append('active_parameter_bounds')
    if any(row['extends_past_bounds'] for row in rows):
        warnings.append('gaussian_range_exceeds_bounds')
    return {'warnings': warnings, 'parameters': rows, 'local_uncertainty': local,
            'correlation_pairs': pairs,
            'identifiability': {'data_rank': rank, 'nullity': n-rank,
                                'relative_threshold': audit['data_rank_relative_threshold'],
                                'scaled_qr_pivots': audit['scaled_qr_pivots'],
                                'active_bounds': active},
            'residuals': {role: residual_summary(items) for role, items in groups.items()},
            'experiments': groups, 'objectives': payload['objectives'],
            'history': history(report, params, groups['train'])}


def build(root, **archive):
    kind = 'archived-inverse' if archive else 'inverse-task'
    payload = gui.audit_payload(kind, dict(root=root, **archive))
    source = payload['source']
    report = bound(root/'run/inverse_report.json', source['report_sha256'])
    audit = bound(root/'audit.json', source['audit_file_sha256'])
    body = {'schema': SCHEMA, 'qualification': payload['qualification'],
            'source': dict(source, kind=kind, view_sha256=payload['view_sha256']),
            'completion': payload['completion'], **diagnostics(payload, report, audit),
            'scope': payload['scope'] + '. Local data rank excludes priors. Marginal 95% Gaussian '
                     'ranges are unconstrained and conditional on the local approximation.'}
    return dict(body, view_sha256=gui.digest(body))
