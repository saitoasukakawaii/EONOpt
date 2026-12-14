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
            prepared = task.prepare(problem,job)
            self.assertEqual(prepared['max_declared_model_callbacks'],plan['max_declared_model_callbacks'])
            self.assertEqual(prepared['identity']['problem_sha256'],plan['problem_sha256'])
            self.assertEqual(prepared['identity']['specs'],
                             {x['name']:x['spec_sha256'] for x in plan['bindings']})
            self.assertFalse((job/'run').exists())
            status = task.run(job)
            self.assertTrue(status['stationary'])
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
                self.assertAlmostEqual(v['payload']['experiments']['holdout'][0]['responses'][0]['final_prediction'],
                                       3000*expected,places=5)
                self.assertEqual((job/'run/inverse_report.json').read_bytes(),raw)


if __name__ == '__main__':
    unittest.main()
