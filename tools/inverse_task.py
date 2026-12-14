"""Trusted local inverse-task control; synchronous execution, no network service."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import re
from pathlib import Path
import tempfile
import os

MAX_JSON = 64 * 1024 * 1024
SCHEMA = 'eonopt.inverse-task.v1'
STATES = {'prepared', 'running', 'execution_failed', 'audit_failed', 'audited'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def read(path):
    def unique(pairs):
        value = dict(pairs)
        require(len(value) == len(pairs), 'duplicate JSON key')
        return value
    def invalid(value):
        raise ValueError('invalid JSON constant: ' + value)
    with Path(path).open('rb') as stream:
        data = stream.read(MAX_JSON + 1)
    require(len(data) <= MAX_JSON, 'task JSON byte limit')
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def write(path, value):
    data = canonical(value) + b'\n'
    require(len(data) <= MAX_JSON, 'task JSON byte limit')
    fd, tmp = tempfile.mkstemp(prefix='.inverse-task-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def seal(body, key):
    return dict(body, **{key: digest(body)})


def verify(value, key):
    require(isinstance(value, dict) and key in value, 'missing task digest')
    require(value[key] == digest({k: v for k, v in value.items() if k != key}),
            'task digest mismatch')
    return value


def snapshot(path):
    """Read and preflight an existing trusted local executable specification."""
    import inverse_problem as ip
    import eonopt_run as runner
    read(Path(path).resolve(strict=True))  # reject duplicate/nonfinite JSON members
    p = ip.load_problem(path)
    identity = {'problem_sha256': p['sha256'], 'specs': {}, 'runtime_material': {}}
    for e in p['experiments']:
        require(canonical(read(e['spec_path'])) == canonical(e['spec']), 'spec changed during preflight')
        req, _ = runner.request(e['spec'], p['initial'])
        static = dict(req)
        del static['parameters']
        identity['specs'][e['name']] = e['spec_sha256']
        # Match the existing workbench's exact canonical encoding.
        identity['runtime_material'][e['name']] = runner.digest(runner.canonical(static))
        require(sha(e['spec_path']) == e['spec_sha256'], 'spec changed during preflight')
    require(sha(p['path']) == p['sha256'], 'problem changed during preflight')
    tools = Path(__file__).resolve().parent
    runtime = {name: sha(tools / name) for name in (
        'inverse_task.py', 'inverse_problem.py', 'eonopt_run.py', 'calibration.py',
        'audit_inverse.py', 'slurm_campaign.py', 'slurm_allocation.py')}
    train = sum(e['role'] == 'train' for e in p['experiments'])
    holdout = len(p['experiments']) - train
    max_callbacks = (p['options']['budget'] + 2 + 2 * len(p['names'])) * train + 2 * holdout
    body = {'schema': SCHEMA, 'problem_path': p['path'], 'identity': identity,
            'runtime': runtime,
            'parameters': [{'name': n, 'lower': lo, 'upper': hi, 'initial': x,
                            'prior_mean': m, 'prior_sd': s}
                           for n, lo, hi, x, m, s in zip(p['names'], p['lower'], p['upper'],
                                                       p['initial'], p['mean'], p['sd'])],
            'experiments': [{'name': e['name'], 'role': e['role'],
                             'responses': e['spec']['responses']} for e in p['experiments']],
            'options': p['options'], 'max_declared_model_callbacks': max_callbacks,
            'method': 'full_trajectory_finite_difference'}
    return seal(body, 'task_sha256'), p


def state(task, phase, attempt, **extra):
    return seal(dict(schema='eonopt.inverse-task-state.v1', task_sha256=task['task_sha256'],
                     phase=phase, attempt=attempt, **extra), 'state_sha256')


def bound_snapshot(problem, binding=None):
    """Freeze one controller snapshot and optionally bind an approved GUI plan."""
    task, parsed = snapshot(problem)
    if binding is None:
        return task, parsed
    fields = {'schema', 'plan_sha256', 'contract_sha256', 'request_sha256',
              'problem_sha256', 'specs', 'max_model_callbacks',
              'max_declared_model_callbacks'}
    require(isinstance(binding, dict) and set(binding) == fields and
            binding['schema'] == 'eonopt.inverse-plan-binding.v1', 'invalid plan binding')
    hashes = ('plan_sha256', 'contract_sha256', 'request_sha256', 'problem_sha256')
    require(all(isinstance(binding[k], str) and re.fullmatch(r'[0-9a-f]{64}', binding[k])
                for k in hashes), 'invalid plan binding digest')
    require(binding['problem_sha256'] == task['identity']['problem_sha256'] and
            binding['specs'] == task['identity']['specs'], 'approved plan problem/spec identity mismatch')
    bound, cap = binding['max_declared_model_callbacks'], binding['max_model_callbacks']
    require(type(bound) is int and type(cap) is int and
            0 < bound == task['max_declared_model_callbacks'] <= cap,
            'approved plan callback bound mismatch')
    body = {k: v for k, v in task.items() if k != 'task_sha256'}
    body['plan_binding'] = binding
    return seal(body, 'task_sha256'), parsed


def policy_snapshot(problem, binding=None, policy=None):
    task, parsed = bound_snapshot(problem, binding)
    if policy is None:
        return task, parsed
    require(isinstance(policy, dict) and set(policy) == {
        'schema', 'max_total_model_callbacks'} and
        policy['schema'] == 'eonopt.inverse-execution-policy.v1', 'invalid execution policy')
    cap = policy['max_total_model_callbacks']
    bound = task['max_declared_model_callbacks']
    require(type(cap) is int and type(bound) is int and 0 < bound <= cap,
            'total callback cap below one attempt or invalid')
    body = {k: v for k, v in task.items() if k != 'task_sha256'}
    body['execution_policy'] = policy
    return seal(body, 'task_sha256'), parsed


def budget_summary(task, attempt):
    """Conservative reservations, not measured physical solver launches."""
    policy = task.get('execution_policy')
    if policy is None:
        return None
    require(isinstance(policy, dict) and set(policy) == {
        'schema', 'max_total_model_callbacks'} and
        policy['schema'] == 'eonopt.inverse-execution-policy.v1', 'invalid execution policy')
    cap, bound = policy['max_total_model_callbacks'], task['max_declared_model_callbacks']
    require(type(cap) is int and type(bound) is int and 0 < bound <= cap and
            type(attempt) is int and 0 <= attempt <= cap // bound, 'invalid callback reservation')
    used = attempt * bound
    return {'max_total_model_callbacks': cap, 'reserved_model_callbacks': used,
            'remaining_model_callbacks': cap - used,
            'can_reserve_attempt': cap - used >= bound,
            'accounting': 'full declared bound reserved before each dispatch; no refunds'}


def prepare(problem, root, *, plan_binding=None, max_total_model_callbacks=None):
    root = Path(root).resolve()
    policy = (None if max_total_model_callbacks is None else
              {'schema': 'eonopt.inverse-execution-policy.v1',
               'max_total_model_callbacks': max_total_model_callbacks})
    task, _ = policy_snapshot(problem, plan_binding, policy)
    root.mkdir(exist_ok=False)
    write(root / 'task.json', task)
    write(root / 'state.json', state(task, 'prepared', 0))
    return task


def load(root):
    task = verify(read(root / 'task.json'), 'task_sha256')
    require(task.get('schema') == SCHEMA, 'unsupported task schema')
    value = verify(read(root / 'state.json'), 'state_sha256')
    require(value.get('schema') == 'eonopt.inverse-task-state.v1' and
            value.get('task_sha256') == task['task_sha256'] and value.get('phase') in STATES and
            type(value.get('attempt')) is int and value['attempt'] >= 0, 'invalid task state')
    budget_summary(task, value['attempt'])
    return task, value


@contextmanager
def controller(root):
    lock = root / 'task.lock'
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError('task locked; inspect owner before manual recovery') from None
    try:
        write(lock / 'owner.json', {'pid': os.getpid()})
        yield
    finally:
        (lock / 'owner.json').unlink(missing_ok=True)
        lock.rmdir()


def status(root):
    root = Path(root).resolve(strict=True)
    task, value = load(root)
    result = dict(value)
    # A lock indicates an active or interrupted controller, not proof a PID
    # is currently alive. Status does not steal locks or launch a process.
    if (root / 'task.lock').exists() or (root / 'run/controller.lock').exists():
        phase = 'locked'
    elif value['phase'] == 'running':
        phase = 'interrupted'
    elif value['phase'] == 'audited':
        try:
            good = (sha(root / 'run/inverse_report.json') == value['report_sha256'] and
                    sha(root / 'audit.json') == value['audit_file_sha256'])
        except (OSError, KeyError):
            good = False
        phase = 'audited' if good else 'evidence_changed'
    else:
        phase = value['phase']
    result['status'] = phase
    result['max_declared_model_callbacks'] = task['max_declared_model_callbacks']
    budget = budget_summary(task, value['attempt'])
    if budget is not None:
        result['execution_budget'] = budget
    result['audit_recovery_available'] = False
    if phase == 'audit_failed' and 'recoverable_report_sha256' in value:
        try:
            result['audit_recovery_available'] = (
                sha(root / 'run/inverse_report.json') == value['recoverable_report_sha256'])
        except OSError:
            pass
    return result


def execute(problem, root):
    import inverse_problem as ip
    return ip.execute(problem, root)


def independent_audit(problem, root):
    import audit_inverse as auditor
    return auditor.audit(problem, root)


def completed_state(task, attempt, report, checked, report_sha, audit_sha):
    require(report['identity'] == task['identity'], 'execution identity mismatch')
    records = report['evaluation_receipts']
    calls = report['actual_solver_calls']
    require(isinstance(records, list) and len(records) <= task['max_declared_model_callbacks'] and
            checked['verified_receipts'] == len(records) and type(calls) is int and
            0 <= calls <= len(records), 'declared callback budget or receipt count mismatch')
    reason = report['calibration']['reason']
    gradient, rank = checked['projected_gradient'], checked['data_rank']
    require(isinstance(reason, str) and bool(reason) and type(gradient) in (int, float) and
            math.isfinite(gradient) and gradient >= 0 and type(rank) is int and
            0 <= rank <= len(task['parameters']), 'invalid audit diagnostics')
    # An independently audited report can still be nonstationary.
    return state(task, 'audited', attempt, termination_reason=reason,
                 stationary=(reason == 'converged' and
                             gradient <= task['options']['gradient_tolerance']),
                 projected_gradient=gradient, data_rank=rank, verified_receipts=len(records), actual_solver_calls=calls,
                 report_sha256=report_sha, audit_file_sha256=audit_sha)


def run(root, retry=False):
    root = Path(root).resolve(strict=True)
    with controller(root):
        task, old = load(root)
        require(not (root / 'run/controller.lock').exists(), 'inverse controller locked')
        if old['phase'] == 'audited':
            require(sha(root / 'run/inverse_report.json') == old['report_sha256'] and
                    sha(root / 'audit.json') == old['audit_file_sha256'], 'audited evidence changed')
            return old  # no solver dispatch after completed audit
        require(old['phase'] == 'prepared' or (retry and old['phase'] in
                ('execution_failed', 'audit_failed', 'running')), 'explicit retry required')
        fresh, problem = policy_snapshot(task['problem_path'], task.get('plan_binding'), task.get('execution_policy'))
        require(canonical(fresh) == canonical(task), 'task identity changed; prepare a new task')
        budget = budget_summary(task, old['attempt'])
        require(budget is None or budget['can_reserve_attempt'],
                'cumulative callback budget exhausted; no dispatch')
        attempt = old['attempt'] + 1
        # The atomic state publication reserves a full attempt before any
        # dispatch. A failed/interrupted attempt never refunds this budget.
        write(root / 'state.json', state(task, 'running', attempt))
        phase = 'execution_failed'
        recoverable_sha = None
        try:
            report = execute(problem, root / 'run')
            phase = 'audit_failed'
            require(report['identity'] == task['identity'], 'execution identity mismatch')
            after, _ = policy_snapshot(task['problem_path'], task.get('plan_binding'), task.get('execution_policy'))
            require(canonical(after) == canonical(task), 'task identity changed during execution')
            report_path = root / 'run/inverse_report.json'
            report_sha = sha(report_path)
            require(canonical(read(report_path)) == canonical(report) and
                    sha(report_path) == report_sha, 'execution report changed')
            recoverable_sha = report_sha
            checked = independent_audit(task['problem_path'], root / 'run')
            require(sha(report_path) == report_sha, 'report changed during audit')
            audit_path = root / 'audit.json'
            write(audit_path, checked)
            final = completed_state(task, attempt, report, checked, report_sha, sha(audit_path))
            write(root / 'state.json', final)
            return final
        except Exception as exc:
            extra = {'error_kind': type(exc).__name__}
            if phase == 'audit_failed' and recoverable_sha is not None:
                extra['recoverable_report_sha256'] = recoverable_sha
            write(root / 'state.json', state(task, phase, attempt, **extra))
            raise


def recover_audit(root):
    """Re-audit a frozen completed report after an audit failure, without dispatch."""
    root = Path(root).resolve(strict=True)
    with controller(root):
        task, old = load(root)
        require(not (root / 'run/controller.lock').exists(), 'inverse controller locked')
        require(old['phase'] == 'audit_failed' and old['attempt'] > 0 and
                'recoverable_report_sha256' in old, 'recoverable audit failure required')
        fresh, _ = policy_snapshot(task['problem_path'], task.get('plan_binding'), task.get('execution_policy'))
        require(canonical(fresh) == canonical(task), 'task identity changed')
        report_path = root / 'run/inverse_report.json'
        report_sha = old['recoverable_report_sha256']
        require(sha(report_path) == report_sha, 'recoverable report changed')
        report = read(report_path)
        require(sha(report_path) == report_sha and report['identity'] == task['identity'],
                'recoverable report changed or identity mismatch')
        checked = independent_audit(task['problem_path'], root / 'run')
        after, _ = policy_snapshot(task['problem_path'], task.get('plan_binding'), task.get('execution_policy'))
        require(canonical(after) == canonical(task) and sha(report_path) == report_sha,
                'task or report changed during recovery')
        audit_path = root / 'audit.json'
        # Validate the derived completion before publishing the audit/state.
        audit_sha = hashlib.sha256(canonical(checked) + b'\n').hexdigest()
        final = completed_state(task, old['attempt'], report, checked, report_sha, audit_sha)
        write(audit_path, checked)
        require(sha(audit_path) == audit_sha, 'audit changed during recovery')
        write(root / 'state.json', final)
        return final


def verify_task(root):
    """Re-audit raw solver receipts, with no model dispatch or state change."""
    root = Path(root).resolve(strict=True)
    with controller(root):
        task, old = load(root)
        require(old['phase'] == 'audited' and not (root / 'run/controller.lock').exists(),
                'completed unlocked audit required')
        fresh, _ = policy_snapshot(task['problem_path'], task.get('plan_binding'), task.get('execution_policy'))
        require(canonical(fresh) == canonical(task), 'task identity changed')
        report_path, audit_path = root / 'run/inverse_report.json', root / 'audit.json'
        require(sha(report_path) == old['report_sha256'] and
                sha(audit_path) == old['audit_file_sha256'], 'audited evidence changed')
        checked = independent_audit(task['problem_path'], root / 'run')
        require(sha(report_path) == old['report_sha256'] and
                sha(audit_path) == old['audit_file_sha256'] and
                canonical(checked) == canonical(read(audit_path)), 'audit recomputation mismatch')
        expected = completed_state(task, old['attempt'], read(report_path), checked,
                                   old['report_sha256'], old['audit_file_sha256'])
        require(canonical(expected) == canonical(old), 'audited state summary mismatch')
        return old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    cmd = sub.add_parser('prepare')
    cmd.add_argument('--problem', type=Path, required=True)
    cmd.add_argument('--max-total-model-callbacks', type=int)
    for name in ('run', 'status', 'verify', 'recover-audit'):
        cmd = sub.add_parser(name)
        if name == 'run':
            cmd.add_argument('--retry', action='store_true')
    for cmd in sub.choices.values():
        cmd.add_argument('--root', type=Path, required=True)
    a = parser.parse_args()
    try:
        result = (prepare(a.problem, a.root, max_total_model_callbacks=a.max_total_model_callbacks)
                  if a.command == 'prepare' else
                  run(a.root, a.retry) if a.command == 'run' else
                  recover_audit(a.root) if a.command == 'recover-audit' else
                  verify_task(a.root) if a.command == 'verify' else status(a.root))
        print(canonical(result).decode('ascii'))
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
