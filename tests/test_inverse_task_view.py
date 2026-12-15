import copy
import shutil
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

    def test_workbench_no_accepted_step_and_active_bound(self):
        import inverse_workbench as bench
        params = self.plan['parameters']
        params[0]['initial'] = 2.
        self.report['initial'] = [2.]
        for record in self.report['evaluation_receipts']:
            record['parameters'] = [2.]
        self.report['physical_weighted_sensitivity_columns'] = [[0.,0.]]
        self.report['evaluation_receipts'].append(dict(purpose='optimization', experiment='T',
                                                        parameters=[2.], objective=.125))
        self.report['calibration'].update(trace=[], evaluations=1, objective=.125+.5*(1.5/2)**2)
        self.audit.update(scaled_qr_pivots=[], data_rank=0, data_rank_relative_threshold=1e-8)
        self.config['parameters'] = copy.deepcopy(params)
        result = bench.diagnostics(self.build(), self.report, self.audit)
        self.assertEqual(result['history']['accepted'], [])
        self.assertIn('active_parameter_bounds', result['warnings'])
        self.assertIn('stationarity_not_confirmed', result['warnings'])
        self.assertEqual(result['identifiability']['active_bounds'], ['x'])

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
            root = Path(folder)/'original'
            root.mkdir()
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
                raw=folder/receipt['attempt']/'responses.json'
                original=raw.read_bytes()
                raw.write_text('{"responses":[99]}', encoding='ascii')
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    view.build(work)
                raw.write_bytes(original)
            # Reuse the same completed run. The original workspace no
            # longer exists, and the archived provider must not preflight
            # or dispatch any executable.
            import archived_inverse_view as archive
            import gui_view as gui
            moved=root.parent/'relocated archive'
            shutil.move(str(root),str(moved))
            self.assertFalse(root.exists())
            job=moved/'job'
            request=moved/'archive-request.json'
            request.write_bytes(gui.canonical({'schema':gui.REQUEST,'kind':'archived-inverse',
                'evidence':{'root':'job','problem':'problem.json',
                            'specs':{'train':'train.json','holdout':'holdout.json'}}}))
            result_path=moved/'archived-view.json'
            state_bytes=(job/'state.json').read_bytes()
            problem_bytes=(moved/'problem.json').read_bytes()
            with patch.object(task,'snapshot',side_effect=AssertionError('unexpected preflight')), \
                 patch.object(task,'execute',side_effect=AssertionError('unexpected model dispatch')):
                result=gui.build(request,result_path)
                gui.publish(result_path,result)
                self.assertEqual(gui.verify(request,result_path),result)
                payload=result['payload']
                self.assertEqual(payload['qualification'],'relocated_receipt_and_finite_difference_audit')
                self.assertEqual(payload['parameters'],v['parameters'])
                self.assertEqual(payload['experiments'],v['experiments'])
                self.assertFalse(payload['archive_replay']['runtime_preflight_performed'])
                diagnostic = moved/'workbench-request.json'
                diagnostic.write_bytes(gui.canonical(dict(task.read(request), kind='inverse-workbench')))
                wb = gui.build(diagnostic, moved/'workbench.json')['payload']
                self.assertEqual(wb['source']['kind'], 'archived-inverse')
                self.assertEqual(wb['source']['view_sha256'], payload['view_sha256'])
                self.assertEqual(wb['correlation_pairs'], [])
                self.assertEqual(wb['identifiability']['nullity'], 0)
                self.assertEqual(wb['history']['accepted'][-1]['parameters'], [v['parameters'][0]['recovered']])
                self.assertEqual((job/'state.json').read_bytes(),state_bytes)
                self.assertEqual((moved/'problem.json').read_bytes(),problem_bytes)
                self.assertFalse((job/'task.lock').exists())
                with self.assertRaisesRegex(ValueError,'hash mismatch'):
                    archive.build(job,moved/'problem.json',{'train':moved/'holdout.json',
                                                           'holdout':moved/'train.json'})
                with self.assertRaisesRegex(ValueError,'aliases evidence'):
                    gui.build(request,job/'view.json')
                raw=job/'run/evaluations'/report['evaluation_receipts'][0]['key']/receipt['attempt']/'responses.json'
                raw.write_text('{"responses":[99]}',encoding='ascii')
                with self.assertRaisesRegex(ValueError,'hash mismatch'):
                    gui.verify(request,result_path)


if __name__ == '__main__':
    unittest.main()
