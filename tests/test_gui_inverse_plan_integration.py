"""Actual manufactured model through the compiled GUI plan, task and audit."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_gui_inverse_plan import fixture, gp, planner
import inverse_task as task
import gui_view as gui


class PlanIntegration(unittest.TestCase):
    def test_mixed_units_to_audited_task(self):
        with tempfile.TemporaryDirectory(prefix='eonopt plan integration ') as folder:
            root = Path(folder)
            config, request, _ = fixture(root)
            cfg, req, problem = [root/x for x in ('config.json','request.json','problem.json')]
            cfg.write_bytes(gp.canonical(config))
            req.write_bytes(gp.canonical(request))
            plan = planner.from_files(cfg,req)
            gp.publish(problem,plan['problem'])
            planner.verify_problem(problem,plan)
            job = root/'job'
            prepared = planner.prepare_bound(cfg, req, problem, job, plan['plan_sha256'],
                                             max_total_model_callbacks=46)
            self.assertEqual(task.status(job)['execution_budget']['remaining_model_callbacks'], 46)
            self.assertEqual(prepared['plan_binding']['plan_sha256'], plan['plan_sha256'])
            self.assertEqual(prepared['plan_binding']['contract_sha256'], plan['contract_sha256'])
            self.assertEqual(prepared['plan_binding']['request_sha256'], plan['request_sha256'])
            self.assertEqual(task.verify(prepared, 'task_sha256'), prepared)
            self.assertEqual(prepared['max_declared_model_callbacks'],plan['max_declared_model_callbacks'])
            self.assertEqual(prepared['identity']['problem_sha256'],plan['problem_sha256'])
            self.assertEqual(prepared['identity']['specs'],
                             {x['name']:x['spec_sha256'] for x in plan['bindings']})
            self.assertFalse((job/'run').exists())
            status = task.run(job)
            self.assertTrue(status['stationary'])
            self.assertEqual(task.status(job)['execution_budget']['remaining_model_callbacks'], 0)
            self.assertEqual(status['data_rank'],1)
            self.assertGreater(status['actual_solver_calls'],0)
            self.assertLessEqual(status['verified_receipts'],46)
            report = task.read(job/'run/inverse_report.json')
            expected = (400*1.4+.25)/400.25
            self.assertAlmostEqual(report['calibration']['parameters'][0],expected,places=7)
            self.assertAlmostEqual(report['posterior']['covariance'][0][0],1/400.25,places=10)
            self.assertLess(report['holdout_final'],report['holdout_initial'])
            raw = (job/'run/inverse_report.json').read_bytes()
            view_request, view = root/'view-request.json',root/'view.json'
            view_request.write_bytes(gui.canonical({'schema':gui.REQUEST,'kind':'inverse-task',
                                                     'evidence':{'root':'job'}}))
            with patch.object(task,'execute',side_effect=AssertionError('unexpected model dispatch')):
                self.assertEqual(task.verify_task(job),status)
                self.assertEqual(task.run(job),status)
                v = gui.build(view_request,view)
                gui.publish(view,v)
                self.assertEqual(gui.verify(view_request,view),v)
                self.assertEqual(v['payload']['source']['plan_sha256'], plan['plan_sha256'])
                self.assertEqual(v['payload']['completion']['execution_budget']['reserved_model_callbacks'], 46)
                self.assertAlmostEqual(v['payload']['experiments']['holdout'][0]['responses'][0]['final_prediction'],
                                       3000*expected,places=5)
                self.assertEqual((job/'run/inverse_report.json').read_bytes(),raw)


class BoundPrepare(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='eonopt bound prepare ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        config, request, _ = fixture(self.root)
        self.cfg, self.req, self.problem, self.job = [
            self.root/x for x in ('config.json', 'request.json', 'problem.json', 'job')]
        self.cfg.write_bytes(gp.canonical(config))
        self.req.write_bytes(gp.canonical(request))
        self.plan = planner.from_files(self.cfg, self.req)
        gp.publish(self.problem, self.plan['problem'])

    def prepare(self, approval=None):
        return planner.prepare_bound(self.cfg, self.req, self.problem, self.job,
                                     self.plan['plan_sha256'] if approval is None else approval)

    def test_wrong_approval_and_problem_bytes(self):
        with patch.object(task, 'execute', side_effect=AssertionError('dispatch')):
            with self.assertRaisesRegex(ValueError, 'approved plan digest'):
                self.prepare('0'*64)
            self.assertFalse(self.job.exists())
            self.problem.write_bytes(self.problem.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError, 'problem differs'):
                self.prepare()
            self.assertFalse(self.job.exists())

    def test_spec_change_between_plan_and_snapshot(self):
        spec = self.root/'train.json'
        snapshot = task.snapshot
        def changed(path):
            spec.write_bytes(spec.read_bytes()+b'\n')
            return snapshot(path)
        with patch.object(task, 'snapshot', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'approved plan problem/spec identity'):
                self.prepare()
        self.assertFalse(self.job.exists())

    def test_problem_change_between_plan_and_snapshot(self):
        snapshot = task.snapshot
        def changed(path):
            self.problem.write_bytes(self.problem.read_bytes()+b'\n')
            return snapshot(path)
        with patch.object(task, 'snapshot', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'approved plan problem/spec identity'):
                self.prepare()
        self.assertFalse(self.job.exists())

    def test_persisted_binding_and_no_clobber(self):
        with patch.object(task, 'execute', side_effect=AssertionError('dispatch')):
            prepared = self.prepare()
            self.assertEqual(prepared, task.read(self.job/'task.json'))
            self.assertEqual(prepared, task.bound_snapshot(self.problem, prepared['plan_binding'])[0])
            self.assertEqual(task.status(self.job)['status'], 'prepared')
            self.assertFalse((self.job/'run').exists())
            before = (self.job/'task.json').read_bytes()
            with self.assertRaises(FileExistsError):
                self.prepare()
            self.assertEqual(before, (self.job/'task.json').read_bytes())
            spec = self.root/'train.json'
            spec.write_bytes(spec.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError, 'approved plan problem/spec identity'):
                task.run(self.job)
            self.assertEqual(task.status(self.job)['status'], 'prepared')
            self.assertFalse((self.job/'run').exists())


if __name__ == '__main__':
    unittest.main()
