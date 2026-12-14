import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import inverse_task_view as view


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        params = [{'name': 'x', 'lower': 0., 'upper': 2., 'initial': .5, 'prior_mean': .5, 'prior_sd': 2.}]
        self.plan = {'task_sha256': 'task', 'parameters': params, 'options': {'gradient_tolerance': 1e-6},
                     'experiments': [{'name': 'T', 'role': 'train', 'responses': ['pressure', 'flow']},
                                     {'name': 'H', 'role': 'holdout', 'responses': ['flow']}]}
        self.state = {'phase': 'audited', 'task_sha256': 'task', 'state_sha256': 'state',
                      'report_sha256': 'report', 'audit_file_sha256': 'audit', 'stationary': False,
                      'termination_reason': 'evaluation_limit', 'actual_solver_calls': 4}
        self.config = {'parameters': copy.deepcopy(params), 'experiments': [
            {'name': 'T', 'role': 'train', 'observed': [2., 1.], 'sigma': [2., 1.]},
            {'name': 'H', 'role': 'holdout', 'observed': [3.], 'sigma': [.5]}]}
        self.report = {'names': ['x'], 'initial': [.5], 'calibration': {'parameters': [2.]},
                       'posterior': {'covariance': [[.25]], 'standard_deviation': [999.]},
                       'data_objective_initial': 1., 'data_objective_final': .125,
                       'holdout_initial': 2., 'holdout_final': .5, 'evaluation_receipts': []}
        self.audit = {'projected_gradient': .1, 'data_rank': 1, 'verified_receipts': 4,
                      'unique_evaluations': 4, 'posterior_inverse_error': 0.}
        self.responses = {}
        for purpose, name, point, values, obj in (
                ('initial_audit', 'T', [.5], [0., 2.], 1.),
                ('final_audit', 'T', [2.], [2., .5], .125),
                ('initial_holdout', 'H', [.5], [2.], 2.),
                ('final_holdout', 'H', [2.], [3.5], .5)):
            self.responses[purpose] = values
            self.report['evaluation_receipts'].append(dict(purpose=purpose, experiment=name, parameters=point,
                                                            key=purpose, objective=obj))

    def build(self):
        return view.assemble(self.plan, self.state, self.report, self.audit, self.config,
                             lambda rec: self.responses[rec['key']])

    def test_projection(self):
        v = self.build()
        self.assertEqual(v['parameters'][0]['local_sd'], .5)
        self.assertEqual(v['parameters'][0]['bound'], 'upper')
        self.assertIsNone(v['parameters'][0]['unit'])
        self.assertEqual(v['local_uncertainty']['correlation'], [[1.]])
        self.assertFalse(v['completion']['stationary'])
        self.assertEqual(v['objectives']['holdout']['final_objective'], .5)
        row = v['experiments']['train'][0]['responses'][1]
        self.assertEqual(row['final_weighted_residual'], -.5)
        self.assertEqual(v['view_sha256'], view.digest({k: x for k, x in v.items() if k != 'view_sha256'}))
        self.assertEqual(self.build(), v)

    def test_reject_wrong_endpoint_and_role(self):
        self.responses['final_holdout'] = [4.]
        with self.assertRaisesRegex(ValueError, 'endpoint objective'):
            self.build()
        self.responses['final_holdout'] = [3.5]
        self.config['experiments'][0]['role'] = 'holdout'
        with self.assertRaisesRegex(ValueError, 'experiment layout'):
            self.build()

    def test_reject_missing_endpoint_and_unaudited(self):
        self.report['evaluation_receipts'].pop()
        with self.assertRaisesRegex(ValueError, 'missing audited endpoint'):
            self.build()
        self.state['phase'] = 'running'
        with self.assertRaisesRegex(ValueError, 'audited task required'):
            self.build()

    def test_reject_covariance_and_wrong_group(self):
        self.report['posterior']['covariance'] = [[-1.]]
        with self.assertRaisesRegex(ValueError, 'covariance diagonal'):
            self.build()
        self.report['posterior']['covariance'] = [[.25]]
        self.report['holdout_final'] = 0.
        with self.assertRaisesRegex(ValueError, 'group objective'):
            self.build()

    def test_no_clobber(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'view.json'
            v = self.build()
            view.publish(target, v)
            old = target.read_bytes()
            with self.assertRaises(FileExistsError):
                view.publish(target, {'different': True})
            self.assertEqual(target.read_bytes(), old)
            self.assertEqual(list(Path(folder).iterdir()), [target])


class ActualTaskView(unittest.TestCase):
    def test_actual_model_and_tampering(self):
        import inverse_task as task
        from test_inverse_task_integration import TaskIntegration
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            problem, _ = TaskIntegration().fixture(root)
            work = root/'job'
            task.prepare(problem, work)
            with self.assertRaisesRegex(ValueError, 'completed unlocked'):
                view.build(work)
            state = task.run(work)
            self.assertTrue(state['stationary'])
            # The view must never launch a solver or mutate task state.
            before = (work/'state.json').read_bytes()
            with patch.object(task, 'execute', side_effect=AssertionError('unexpected model dispatch')):
                v = view.build(work)
                dest = root/'view.json'
                view.publish(dest, v)
                self.assertEqual(view.verify(work, dest), v)
                x = (400*1.4+.25)/400.25
                self.assertAlmostEqual(v['parameters'][0]['recovered'], x, places=7)
                self.assertAlmostEqual(v['parameters'][0]['local_sd'], (1/400.25)**.5, places=9)
                self.assertAlmostEqual(v['experiments']['holdout'][0]['responses'][0]['final_prediction'], 3*x, places=7)
                self.assertEqual((work/'state.json').read_bytes(), before)
                v['completion']['stationary'] = False
                v.pop('view_sha256')
                v['view_sha256'] = view.digest(v)
                dest.write_bytes(view.canonical(v))
                with self.assertRaisesRegex(ValueError, 'recomputed evidence'):
                    view.verify(work, dest)
                report = task.read(work/'run/inverse_report.json')
                folder = work/'run/evaluations'/report['evaluation_receipts'][0]['key']
                receipt = task.read(folder/'success.json')
                (folder/receipt['attempt']/'responses.json').write_text('{"responses":[99]}', encoding='ascii')
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    view.build(work)


if __name__ == '__main__':
    unittest.main()
