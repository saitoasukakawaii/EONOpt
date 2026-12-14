"""Read-only GUI view of independently audited local inverse tasks."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

SCHEMA = 'eonopt.inverse-task-view.v1'
LIMIT = 64 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def vector(value, n):
    require(isinstance(value, list) and len(value) == n and all(map(finite, value)), 'invalid finite vector')
    return value


def assemble(plan, state, report, audit, config, read_responses):
    """Project already audited evidence; never accept an unaudited report in build()."""
    require(state['phase'] == 'audited' and state['task_sha256'] == plan['task_sha256'], 'audited task required')
    params = plan['parameters']
    n = len(params)
    names = [p['name'] for p in params]
    require(n > 0 and report['names'] == names and config['parameters'] == params, 'parameter layout mismatch')
    initial = vector(report['initial'], n)
    final = vector(report['calibration']['parameters'], n)
    require(initial == [p['initial'] for p in params], 'initial point mismatch')
    require(all(p['lower'] <= x <= p['upper'] for p, x in zip(params, final)), 'final point outside bounds')
    cov = report['posterior']['covariance']
    require(isinstance(cov, list) and len(cov) == n, 'covariance shape')
    cov = [vector(row, n) for row in cov]
    require(all(cov[i][i] > 0 for i in range(n)), 'nonpositive covariance diagonal')
    sd = [math.sqrt(cov[i][i]) for i in range(n)]
    # Reconstruct SD, not the independently unaudited archived SD field.
    corr = [[(cov[i][j] / sd[i]) / sd[j] for j in range(n)] for i in range(n)]
    require(all(finite(v) and abs(v) <= 1 + 1e-7 for row in corr for v in row), 'invalid correlation')
    parameters = [dict(p, recovered=x, local_sd=s, unit=None,
                       bound='lower' if x == p['lower'] else 'upper' if x == p['upper'] else 'interior')
                  for p, x, s in zip(params, final, sd)]
    records = {}
    points = {'initial_audit': initial, 'initial_holdout': initial,
              'final_audit': final, 'final_holdout': final}
    for rec in report['evaluation_receipts']:
        purpose = rec['purpose']
        if purpose in points and rec['parameters'] == points[purpose]:
            records.setdefault((purpose, rec['experiment']), rec)
    require(len(config['experiments']) == len(plan['experiments']), 'experiment count mismatch')
    groups = {'train': [], 'holdout': []}
    for ex, frozen in zip(config['experiments'], plan['experiments']):
        name, role = ex['name'], ex['role']
        require(name == frozen['name'] and role == frozen['role'] and role in groups, 'experiment layout mismatch')
        labels = frozen['responses']
        observed = vector(ex['observed'], len(labels))
        sigma = vector(ex['sigma'], len(labels))
        require(all(s > 0 for s in sigma), 'invalid observation scales')
        a, b = ('initial_audit', 'final_audit') if role == 'train' else ('initial_holdout', 'final_holdout')
        before = records.get((a, name))
        after = records.get((b, name))
        require(before is not None and after is not None, 'missing audited endpoint')
        x0 = vector(read_responses(before), len(labels))
        x1 = vector(read_responses(after), len(labels))
        r0 = [(x-y)/s for x, y, s in zip(x0, observed, sigma)]
        r1 = [(x-y)/s for x, y, s in zip(x1, observed, sigma)]
        j0, j1 = .5*math.fsum(v*v for v in r0), .5*math.fsum(v*v for v in r1)
        require(all(math.isfinite(v) for v in (j0, j1)) and
                math.isclose(j0, before['objective'], rel_tol=2e-8, abs_tol=1e-12) and
                math.isclose(j1, after['objective'], rel_tol=2e-8, abs_tol=1e-12), 'endpoint objective mismatch')
        groups[role].append({'name': name, 'initial_objective': j0, 'final_objective': j1,
                             'initial_receipt_key': before['key'], 'final_receipt_key': after['key'],
                             'responses': [{'name': label, 'unit': None, 'observed': y, 'sigma': s,
                                            'initial_prediction': v0, 'final_prediction': v1,
                                            'initial_weighted_residual': z0, 'final_weighted_residual': z1}
                                           for label, y, s, v0, v1, z0, z1 in zip(labels, observed, sigma, x0, x1, r0, r1)]})
    objectives = {}
    for role, keys in (('train', ('data_objective_initial', 'data_objective_final')),
                       ('holdout', ('holdout_initial', 'holdout_final'))):
        require(bool(groups[role]), 'missing experiment role')
        objectives[role] = {}
        for metric, key in zip(('initial_objective', 'final_objective'), keys):
            value = math.fsum(e[metric] for e in groups[role])
            require(math.isclose(value, report[key], rel_tol=2e-8, abs_tol=1e-12), 'group objective mismatch')
            objectives[role][metric] = value
    # Do not present optimizer traces, termination reason or call counts as independently instrumented.
    body = {'schema': SCHEMA, 'qualification': 'independent_receipt_and_finite_difference_audit',
            'source': {k: state[k] for k in ('task_sha256', 'state_sha256', 'report_sha256', 'audit_file_sha256')},
            'completion': {'stationary': state['stationary'], 'reported_termination_reason': state['termination_reason'],
                           'projected_gradient': audit['projected_gradient'], 'gradient_tolerance': plan['options']['gradient_tolerance'],
                           'data_rank': audit['data_rank'], 'parameter_count': n, 'verified_receipts': audit['verified_receipts'],
                           'unique_evaluations': audit['unique_evaluations'], 'reported_solver_calls': state['actual_solver_calls']},
            'parameters': parameters, 'objectives': objectives, 'experiments': groups,
            'local_uncertainty': {'parameter_order': names, 'covariance': cov, 'correlation': corr,
                                  'inverse_error': audit['posterior_inverse_error'],
                                  'scope': 'local unconstrained Gaussian approximation; not a bounded or nonlinear posterior'},
            'scope': 'trusted local supplied receipts only; units not declared by schema-1; not an authenticated execution, global identifiability or clinical certificate'}
    if 'plan_binding' in plan:
        body['source']['plan_sha256'] = plan['plan_binding']['plan_sha256']
    if 'execution_policy' in plan:
        from inverse_task import budget_summary
        body['completion']['execution_budget'] = budget_summary(plan, state['attempt'])
    return dict(body, view_sha256=digest(body))


def build(root):
    import inverse_task as task
    import re
    root = Path(root).resolve(strict=True)
    with task.controller(root):
        plan, state = task.load(root)
        require(state['phase'] == 'audited' and not (root/'run/controller.lock').exists(),
                'completed unlocked audit required')
        fresh, _ = task.policy_snapshot(plan['problem_path'], plan.get('plan_binding'), plan.get('execution_policy'))
        require(canonical(fresh) == canonical(plan), 'task identity changed')
        def bound(path, sha256):
            require(task.sha(path) == sha256, 'evidence changed after audit')
            value = task.read(path)
            require(task.sha(path) == sha256, 'evidence changed during read')
            return value
        report_path = root/'run/inverse_report.json'
        report = bound(report_path, state['report_sha256'])
        checked = task.independent_audit(plan['problem_path'], root/'run')
        require(task.sha(report_path) == state['report_sha256'], 'report changed during audit')
        audit = bound(root/'audit.json', state['audit_file_sha256'])
        require(canonical(checked) == canonical(audit), 'audit recomputation mismatch')
        expected = task.completed_state(plan, state['attempt'], report, checked,
                                        state['report_sha256'], state['audit_file_sha256'])
        require(canonical(expected) == canonical(state), 'audited state summary mismatch')
        config = bound(Path(plan['problem_path']), plan['identity']['problem_sha256'])
        def read_responses(rec):
            key = rec['key']
            require(re.fullmatch(r'[0-9a-f]{64}', key), 'invalid receipt key')
            folder = root/'run/evaluations'/key
            receipt = task.read(folder/'success.json')
            attempt = receipt['attempt']
            require(receipt['key'] == key and receipt['status'] == 'success' and
                    re.fullmatch(r'attempt-[0-9a-f]{32}', attempt), 'invalid receipt')
            data = bound(folder/attempt/'responses.json', receipt['response_sha256'])['responses']
            require(data == receipt['responses'], 'receipt responses changed')
            return data
        return assemble(plan, state, report, audit, config, read_responses)


def publish(path, view):
    """Atomic, no-clobber publication, including existing input files/symlinks."""
    data = canonical(view) + b'\n'
    require(len(data) <= LIMIT, 'view byte limit')
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix='.inverse-view-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)  # fail closed rather than overwrite any evidence
    finally:
        os.unlink(tmp)


def verify(root, path):
    import inverse_task as task
    expected = build(root)
    require(canonical(task.read(path)) == canonical(expected), 'view does not match recomputed evidence')
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('build', 'verify'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--root', type=Path, required=True)
        cmd.add_argument('--view', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'build':
            result = build(args.root)
            publish(args.view, result)
        else:
            result = verify(args.root, args.view)
        print(result['view_sha256'])
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
