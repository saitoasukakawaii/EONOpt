"""Independent arithmetic and one-attempt controller tests; injected native process."""
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import native_periodic_audit as audit
import native_periodic_task as task
import gui_view as gui


def fixture():
    req={'schema':'eonopt.native-periodic-request.v1','parameters':[
        {'name':'x','unit':'1','lower':1.,'upper':3.,'initial':1.5,'scale':'linear','prior_mean':3.,'prior_sd':1.}],
        'experiments':[{'name':'a','role':'train','observations':[{}]},
                       {'name':'h','role':'holdout','observations':[{}]}],
        'training_budget':5,'holdout_budget':1,'options':{'max_evaluations':5,'gradient_tolerance':1e-8}}
    result={'schema':'eonopt.native-periodic-result.v1','status':'stationary',
            'parameters':[{'name':'x','unit':'1','value':2.}],
            'unit_coordinates':[.5],'unit_gradient':[0.],
            'prior_residual':[-1.],'prior_jacobian_diagonal':[2.],
            'training_residual':[1.],'training_jacobian_unit':[[2.]],'holdout_residual':[.5],
            'training_objective':.5,'holdout_objective':.125,'map_objective':1.,'prior_objective':.5,
            'training_costs':[{'name':'a','rows':1,'objective':.5}],
            'holdout_costs':[{'name':'h','rows':1,'objective':.125}],
            'training_experiments':1,'holdout_experiments':1,'training_budget':5,'holdout_budget':1,
            'training_model_callbacks':3,'holdout_model_callbacks':1,'projected_gradient':0.,
            'data_rank':1,'augmented_rank':1,'covariance_status':'available','covariance_inverse_error':0.,
            'unit_covariance':[[.125]],'physical_covariance':[[.5]]}
    return req,result


class Algebra(unittest.TestCase):
    def test_arithmetic_and_corruption(self):
        req,result=fixture()
        checked=audit.audit(req,result)
        self.assertEqual(checked['data_rank'],1)
        self.assertEqual(checked['inverse_error'],0.)
        for key,value in [('physical_covariance',[[.7]]),('data_rank',0),
                          ('holdout_model_callbacks',0),('prior_residual',[2.]),('unit_gradient',[1.])]:
            broken=copy.deepcopy(result);broken[key]=value
            with self.assertRaises(ValueError):
                audit.audit(req,broken)

    def test_prior_does_not_create_data_rank(self):
        req,result=fixture()
        req['parameters'][0]['prior_mean']=2.
        result.update(training_jacobian_unit=[[0.]],data_rank=0,prior_residual=[0.],
                      prior_objective=0.,map_objective=.5,unit_covariance=[[.25]],physical_covariance=[[1.]])
        checked=audit.audit(req,result)
        self.assertEqual((checked['data_rank'],checked['augmented_rank']),(0,1))


class Task(unittest.TestCase):
    def test_one_attempt_and_zero_dispatch_view(self):
        req,result=fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            exe=root/'runner';exe.write_bytes(b'fixture')
            request=root/'request.json';request.write_bytes(gui.canonical(req))
            calls=[]
            def process(args,**kw):
                calls.append(args[1])
                if args[1]=='validate':
                    value={'schema':result['schema'],'status':'validated_configuration',
                           'periodic_model_callbacks':0,'training_budget':5,'holdout_budget':1}
                    return subprocess.CompletedProcess(args,0,stdout=gui.canonical(value))
                kw['stdout'].write(gui.canonical(result))
                return subprocess.CompletedProcess(args,0)
            job=root/'job'
            with patch.object(task.subprocess,'run',side_effect=process):
                plan=task.preview(request,exe)
                with self.assertRaisesRegex(ValueError,'approved'):
                    task.prepare(request,exe,job,'0'*64)
                self.assertFalse(job.exists())
                task.prepare(request,exe,job,plan['task_sha256'])
                state=task.run(job)
                self.assertEqual(state['reserved_callbacks'],6)
                self.assertEqual(task.verify(job),state)
                self.assertEqual(task.run(job),state)
                v=task.build(job)
                self.assertEqual(v['qualification'],'native_report_algebra_audit')
                self.assertEqual(calls.count('fit'),1)
                (job/'result.json').write_bytes(b'{}')
                with self.assertRaisesRegex(ValueError,'evidence changed'):
                    task.verify(job)
                self.assertEqual(calls.count('fit'),1)


if __name__=='__main__':
    unittest.main()
