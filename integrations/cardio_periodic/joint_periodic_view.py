"""Build or verify a read-only GUI view of audited synthetic periodic evidence."""
import argparse
import csv
import json
import math
from pathlib import Path

import audit_joint_periodic as audit

SCHEMA = 'eonopt.joint-periodic-view.v1'
UNITS = ('mmHg*s/mL', 'mmHg', 'mmHg')
OBSERVATIONS = (
    ('initial_volume', 'mL', 0., 0.),
    ('initial_pressure', 'mmHg', 0., 0.),
    ('endpoint_pressure', 'mmHg', .2, .2),
    ('inlet_interval_transport', 'mL', .2, .35),
    ('inlet_cycle_transport', 'mL', 0., 1.),
    ('endpoint_volume', 'mL', 1., 1.),
)


def correlation(covariance, sd):
    result = []
    for i, row in enumerate(covariance):
        values = []
        for j, value in enumerate(row):
            c = (value / sd[i]) / sd[j]
            audit.require(math.isfinite(c) and abs(c) <= 1. + 1e-12,
                          'invalid correlation')
            # Only clip arithmetic roundoff at the exact mathematical limit.
            values.append(max(-1., min(1., c)))
        result.append(values)
    return result


def build(summary, rows):
    """Recompute the independent audit. Never trust a standalone pass flag/hash."""
    audit.require(len(summary) <= audit.MAX_BYTES and len(rows) <= audit.MAX_BYTES,
                  'evidence byte limit')
    checked = audit.audit(summary, rows)
    p = checked['parameters']
    baseline, planned = checked['physical_sd'], checked['prospective']['physical_sd']
    parameters = []
    for i, name in enumerate(audit.NAMES):
        parameters.append({'name': name, 'unit': UNITS[i], 'initial': audit.START[i],
                           'fixture_truth': audit.TRUTH[i], 'recovered': p[name],
                           'baseline_local_sd': baseline[i], 'planned_local_sd': planned[i],
                           'planned_relative_sd_reduction': 1. - planned[i] / baseline[i]})
    # Audit validates every row, case and index before this presentation step.
    by_case = {}
    for name, index, residual, *jacobian in audit.csv_rows(rows)[1:]:
        by_case.setdefault(name, []).append((residual, [audit.finite(x) for x in jacobian]))
    observations = []
    for role, cases in (('training', ('training_a', 'training_b')),
                        ('holdout', ('holdout',))):
        prefix = 'train' if role == 'training' else 'holdout'
        for i, name in enumerate(cases):
            series = []
            for j, (channel, unit, t0, t1) in enumerate(OBSERVATIONS):
                row = i * len(OBSERVATIONS) + j
                before = by_case[prefix + '_initial'][row]
                after = by_case[prefix + '_final'][row]
                series.append({'channel': channel, 'physical_unit': unit,
                               'start_s': t0, 'end_s': t1,
                               'initial_weighted_residual': audit.finite(before[0]),
                               'final_weighted_residual': audit.finite(after[0]),
                               'final_weighted_unit_jacobian': after[1]})
            observations.append({'name': name, 'role': role, 'observations': series})
    selected = {step['name']: (i, step) for i, step in enumerate(checked['prospective']['selection'])}
    candidates = []
    for name, (ea, rout, column, weight, cost) in audit.CANDIDATES.items():
        choice = selected.get(name)
        candidates.append({'name': name, 'role': 'prospective', 'acquired': False,
                           'elastance_amplitude': ea, 'outlet_resistance': rout,
                           'pressure_parameter': audit.NAMES[column], 'weight': weight,
                           'declared_cost': cost, 'selected_order': choice[0] + 1 if choice else None,
                           'logdet_gain': choice[1]['logdet_gain'] if choice else None,
                           'weighted_unit_jacobian': [r[1] for r in by_case[name]]})
    cov, pcov = checked['physical_covariance'], checked['prospective']['physical_covariance']
    body = {'schema': SCHEMA, 'scope': checked['scope'],
            'qualification': 'independent_numerical_fixture_audit_only',
            'source': {'summary_sha256': checked['summary_sha256'],
                       'rows_sha256': checked['rows_sha256'], 'audit_sha256': checked['audit_sha256']},
            'parameters': parameters,
            'objectives': [{'role': role, 'initial': checked['objectives'][prefix + '_initial'],
                            'final': checked['objectives'][prefix + '_final']}
                           for role, prefix in (('training', 'train'), ('holdout', 'holdout'))],
            'diagnostics': {'data_rank': checked['data_rank'],
                            'training_gradient_inf_norm': checked['training_gradient_inf_norm'],
                            'max_scaled_jacobian_error': checked['max_scaled_jacobian_error'],
                            'reported_training_calls': checked['reported_training_calls']},
            'local_uncertainty': {'parameter_order': list(audit.NAMES),
                                  'coordinate_system': 'physical',
                                  'baseline_covariance': cov, 'baseline_correlation': correlation(cov, baseline),
                                  'planned_covariance': pcov, 'planned_correlation': correlation(pcov, planned),
                                  'kind': 'local_gauss_newton', 'planned_is_observed': False},
            'observations': observations,
            'prospective': {'acquired': False, 'budget': 2, 'spent': checked['prospective']['spent'],
                            'selected': checked['prospective']['selection'], 'candidates': candidates,
                            'jacobian_coordinate_system': 'normalized_parameter',
                            'observation_order': [x[0] for x in OBSERVATIONS]}}
    return dict(body, view_sha256=audit.digest(audit.canonical(body)))


def read_view(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            audit.require(key not in result, 'duplicate JSON key')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('invalid JSON constant: ' + value)
    return json.loads(audit.bounded(path), object_pairs_hook=unique, parse_constant=invalid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('build', 'verify'):
        cmd = sub.add_parser(command)
        for name in ('summary', 'rows', 'view'):
            cmd.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        audit.require(args.view.resolve() not in (args.summary.resolve(), args.rows.resolve()),
                      'view aliases input')
        result = build(audit.bounded(args.summary), audit.bounded(args.rows))
        if args.command == 'build':
            audit.require(len(audit.canonical(result)) + 1 <= audit.MAX_BYTES, 'view byte limit')
            audit.publish(args.view, result)
        else:
            audit.require(audit.canonical(read_view(args.view)) == audit.canonical(result),
                          'view does not match recomputed audited evidence')
        print(result['view_sha256'])
    except (ValueError, OSError, OverflowError, ZeroDivisionError, RecursionError, csv.Error) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
