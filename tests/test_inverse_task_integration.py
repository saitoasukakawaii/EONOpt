"""Actual external deterministic model / independent receipt audit integration."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import inverse_task as task


class TaskIntegration(unittest.TestCase):
    def fixture(self, root):
        model = root / 'model.py'
        model.write_text("import json,sys\nx=json.load(open('parameters.json'))['x']\n"
                         "json.dump({'responses':[x*float(sys.argv[1])]},open('responses.json','w'))\n",
                         encoding='utf-8')
        experiments = []
        for role, factor in [('train', 2), ('holdout', 3)]:
            spec = {'parameters':['x'], 'responses':['value'], 'deterministic':True,
                    'command':[sys.executable,'model.py',str(factor)], 'inputs':{'model.py':str(model)},
                    'identity':{'solver_revision':'inverse-task-linear-v1','configuration_id':role,
                                'data_id':role,'environment_id':'test','seed':1}}
            (root / (role+'.json')).write_text(json.dumps(spec), encoding='utf-8')
            experiments.append({'name':role,'role':role,'spec':role+'.json',
                                'observed':[1.4*factor],'sigma':[.1]})
        cfg = {'schema':1,'parameters':[{'name':'x','lower':.5,'upper':2.,
                'initial':1.,'prior_mean':1.,'prior_sd':2.}], 'experiments':experiments,
                'options':{'budget':40,'iterations':10,'fd_step':.0001,'gradient_tolerance':1e-6}}
        problem = root / 'problem.json'
        problem.write_text(json.dumps(cfg), encoding='utf-8')
        return problem, model

    def test_actual_run_audit_verify_and_zero_replay(self):
        with tempfile.TemporaryDirectory(prefix='eonopt task ') as folder:
            root = Path(folder)
            problem, model = self.fixture(root)
            work = root / 'job'
            plan = task.prepare(problem, work)
            self.assertEqual(plan['max_declared_model_callbacks'],46)
            self.assertFalse((work/'run').exists())
            self.assertEqual(task.status(work)['status'],'prepared')
            result = task.run(work)
            self.assertEqual(result['phase'],'audited')
            self.assertTrue(result['stationary'])
            self.assertEqual(result['data_rank'],1)
            self.assertGreater(result['actual_solver_calls'],0)
            report_path = work/'run/inverse_report.json'
            report = task.read(report_path)
            expected=(400*1.4+.25)/(400+.25)
            self.assertAlmostEqual(report['calibration']['parameters'][0],expected,places=7)
            self.assertAlmostEqual(report['posterior']['covariance'][0][0],1/400.25,places=10)
            self.assertLess(report['holdout_final'],report['holdout_initial'])
            old = report_path.read_bytes()
            self.assertEqual(task.verify_task(work),result)
            self.assertEqual(task.run(work),result)
            self.assertEqual(report_path.read_bytes(),old)
            self.assertEqual(task.status(work)['attempt'],1)
            key = report['evaluation_receipts'][0]['key']
            folder = work/'run/evaluations'/key
            receipt = task.read(folder/'success.json')
            raw = folder/receipt['attempt']/'responses.json'
            raw.write_text('{"responses":[999]}',encoding='ascii')
            # Quick status checks only the archived summary and audit bytes.
            self.assertEqual(task.status(work)['status'],'audited')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                task.verify_task(work)

    def test_preflight_material_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);problem,model=self.fixture(root);work=root/'job'
            task.prepare(problem,work)
            model.write_text(model.read_text(encoding='utf-8')+'\n# changed input\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'task identity changed'):
                task.run(work)
            self.assertEqual(task.status(work)['status'],'prepared')
            self.assertFalse((work/'run').exists())


if __name__ == '__main__':
    unittest.main()
