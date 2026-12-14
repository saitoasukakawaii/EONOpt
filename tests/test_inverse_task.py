import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import inverse_task as task


class ControllerTests(unittest.TestCase):
    """Local state-machine tests with explicit injected execution/audit callbacks."""
    def install_patch(self, context):
        result = context.start()
        self.addCleanup(context.stop)
        return result

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'task'
        self.problem = Path(temp.name) / 'problem.json'
        self.problem.write_text('{}', encoding='ascii')
        self.plan = task.seal({'schema': task.SCHEMA, 'problem_path': str(self.problem),
                               'identity': {'fixture': 1}, 'runtime': {},
                               'parameters': [{'name': 'x'}], 'experiments': [],
                               'options': {'gradient_tolerance': 1e-7},
                               'max_declared_model_callbacks': 24,
                               'method': 'full_trajectory_finite_difference'}, 'task_sha256')
        self.snap = self.install_patch(patch.object(task, 'snapshot', return_value=(self.plan, {})))
        self.report = {'identity': self.plan['identity'], 'calibration': {'reason': 'converged'},
                       'evaluation_receipts': [{}], 'actual_solver_calls': 1}
        self.exe = self.install_patch(patch.object(task, 'execute', side_effect=self.model))
        self.audit = self.install_patch(patch.object(task, 'independent_audit',
                                                   return_value={'projected_gradient': 1e-9, 'data_rank': 1, 'verified_receipts': 1}))
        task.prepare(self.problem, self.root)

    def model(self, problem, root):
        root.mkdir(exist_ok=True)
        task.write(root / 'inverse_report.json', self.report)
        return self.report

    def test_prepare_run_and_no_replay(self):
        self.assertEqual(task.status(self.root)['status'], 'prepared')
        self.exe.assert_not_called()
        result = task.run(self.root)
        self.assertEqual(result['phase'], 'audited')
        self.assertTrue(result['stationary'])
        self.assertEqual(result['attempt'], 1)
        self.assertEqual(task.status(self.root)['status'], 'audited')
        self.assertEqual(task.verify_task(self.root), result)
        self.assertEqual(task.run(self.root), result)
        self.exe.assert_called_once()
        self.assertEqual(self.audit.call_count, 2)
        with self.assertRaises(FileExistsError):
            task.prepare(self.problem, self.root)

    def test_execution_failure_and_retry(self):
        self.exe.side_effect = RuntimeError('model failed')
        with self.assertRaises(RuntimeError):
            task.run(self.root)
        self.assertEqual(task.status(self.root)['status'], 'execution_failed')
        self.audit.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'explicit retry'):
            task.run(self.root)
        self.exe.side_effect = self.model
        self.assertEqual(task.run(self.root, retry=True)['attempt'], 2)

    def test_audit_failure_and_nonstationary(self):
        self.audit.side_effect = ValueError('bad raw evidence')
        with self.assertRaises(ValueError):
            task.run(self.root)
        self.assertEqual(task.status(self.root)['status'], 'audit_failed')
        self.audit.side_effect = None
        self.audit.return_value = {'projected_gradient': 1e-3, 'data_rank': 1, 'verified_receipts': 1}
        self.report['calibration']['reason'] = 'evaluation_limit'
        result = task.run(self.root, retry=True)
        self.assertEqual(result['phase'], 'audited')
        self.assertFalse(result['stationary'])

    def test_changed_identity_prevents_execution(self):
        changed = copy.deepcopy(self.plan)
        changed['identity']['fixture'] = 2
        changed.pop('task_sha256')
        self.snap.return_value = task.seal(changed, 'task_sha256'), {}
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            task.run(self.root)
        self.exe.assert_not_called()
        self.assertEqual(task.status(self.root)['status'], 'prepared')

    def test_lock_interruption_and_explicit_recovery(self):
        with task.controller(self.root):
            self.assertEqual(task.status(self.root)['status'], 'locked')
            with self.assertRaisesRegex(RuntimeError, 'locked'):
                task.run(self.root)
        task.write(self.root / 'state.json', task.state(self.plan, 'running', 1))
        self.assertEqual(task.status(self.root)['status'], 'interrupted')
        with self.assertRaisesRegex(ValueError, 'explicit retry'):
            task.run(self.root)
        self.assertEqual(task.run(self.root, retry=True)['attempt'], 2)

    def test_callback_budget_and_rehashed_state(self):
        self.report['evaluation_receipts'] = [{}] * 25
        with self.assertRaisesRegex(ValueError, 'budget'):
            task.run(self.root)
        self.assertEqual(task.status(self.root)['status'], 'audit_failed')
        self.report['evaluation_receipts'] = [{}]
        result = task.run(self.root, retry=True)
        result.pop('state_sha256')
        result['stationary'] = False
        task.write(self.root / 'state.json', task.seal(result, 'state_sha256'))
        with self.assertRaisesRegex(ValueError, 'state summary mismatch'):
            task.verify_task(self.root)

    def test_evidence_and_state_integrity(self):
        task.run(self.root)
        self.audit.return_value = {'projected_gradient': .3, 'data_rank': 1, 'verified_receipts': 1}
        with self.assertRaisesRegex(ValueError, 'recomputation mismatch'):
            task.verify_task(self.root)
        path = self.root / 'run/inverse_report.json'
        path.write_text('{}', encoding='ascii')
        self.assertEqual(task.status(self.root)['status'], 'evidence_changed')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            task.run(self.root)
        state = task.read(self.root / 'state.json')
        state['phase'] = 'prepared'
        task.write(self.root / 'state.json', state)
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            task.status(self.root)
        self.exe.assert_called_once()


    def capped_root(self, cap):
        root = self.root.parent / 'capped'
        task.prepare(self.problem, root, max_total_model_callbacks=cap)
        return root

    def test_invalid_total_cap_creates_no_task(self):
        for cap in (0, -1, 23, True, 24.5):
            with self.subTest(cap=cap):
                with self.assertRaisesRegex(ValueError, 'total callback cap'):
                    self.capped_root(cap)
                self.assertFalse((self.root.parent / 'capped').exists())
        self.exe.assert_not_called()

    def test_reservation_before_dispatch_and_failed_retry_cap(self):
        root = self.capped_root(48)
        def fail(problem, run_root):
            active = task.read(root/'state.json')
            self.assertEqual(active['phase'], 'running')
            self.assertEqual(active['attempt'], self.exe.call_count)
            self.assertEqual(task.status(root)['execution_budget']['reserved_model_callbacks'],
                             24*self.exe.call_count)
            raise RuntimeError('failed dispatch')
        self.exe.side_effect = fail
        for retry in (False, True):
            with self.assertRaisesRegex(RuntimeError, 'failed dispatch'):
                task.run(root, retry=retry)
        budget = task.status(root)['execution_budget']
        self.assertEqual(budget['remaining_model_callbacks'], 0)
        self.assertFalse(budget['can_reserve_attempt'])
        old = (root/'state.json').read_bytes()
        with self.assertRaisesRegex(ValueError, 'cumulative callback budget exhausted'):
            task.run(root, retry=True)
        self.assertEqual(self.exe.call_count, 2)
        self.assertEqual((root/'state.json').read_bytes(), old)

    def test_interrupted_attempt_consumes_reservation(self):
        root = self.capped_root(24)
        plan, _ = task.load(root)
        task.write(root/'state.json', task.state(plan, 'running', 1))
        self.assertEqual(task.status(root)['status'], 'interrupted')
        with self.assertRaisesRegex(ValueError, 'cumulative callback budget exhausted'):
            task.run(root, retry=True)
        self.exe.assert_not_called()

    def test_audit_only_recovery_with_exhausted_budget(self):
        root = self.capped_root(24)
        self.audit.side_effect = ValueError('audit temporarily unavailable')
        with self.assertRaisesRegex(ValueError, 'temporarily unavailable'):
            task.run(root)
        status = task.status(root)
        self.assertEqual(status['status'], 'audit_failed')
        self.assertTrue(status['audit_recovery_available'])
        self.assertEqual(status['execution_budget']['remaining_model_callbacks'], 0)
        self.audit.side_effect = None
        result = task.recover_audit(root)
        self.assertEqual(result['attempt'], 1)
        self.assertEqual(result['phase'], 'audited')
        self.assertEqual(task.verify_task(root), result)
        self.assertEqual(task.run(root), result)
        self.exe.assert_called_once()

    def test_audit_recovery_rejects_changed_report(self):
        root = self.capped_root(24)
        self.audit.side_effect = ValueError('audit failed')
        with self.assertRaises(ValueError):
            task.run(root)
        old = (root/'state.json').read_bytes()
        path = root/'run/inverse_report.json'
        path.write_bytes(path.read_bytes()+b'\n')
        self.assertFalse(task.status(root)['audit_recovery_available'])
        with self.assertRaisesRegex(ValueError, 'recoverable report changed'):
            task.recover_audit(root)
        self.assertEqual((root/'state.json').read_bytes(), old)
        self.exe.assert_called_once()
        self.audit.assert_called_once()


if __name__ == '__main__':
    unittest.main()
