"""New file-driven smooth RC inverse fixture; independent affine recurrence."""
import copy
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

EXE=Path(sys.argv.pop(1)).resolve(strict=True)
GRID=[.13,.31,.58,.83,1.]
TRUTH=2.15
PA=10.7
UNIT=133.322/1e-6


def experiment(name,role,ea,rout):
    def elastance(t):
        t=0. if t==1. else t
        if t<.2:
            a=.5*(1-math.cos(math.pi*t/.2))
        elif t<.5:
            a=.5*(1+math.cos(math.pi*(t-.2)/.3))
        else:
            a=0.
        return .55+ea*a
    A,B,last=1.,0.,0.
    for t in GRID:
        h=t-last
        den=1+h*elastance(t)*(1/TRUTH+1/rout)
        A/=den;B=(B+h*PA/TRUTH)/den;last=t
    v0=B/(1-A);v=v0;last=0.;total=0.
    for t in GRID:
        h=t-last
        v=(v+h*PA/TRUTH)/(1+h*elastance(t)*(1/TRUTH+1/rout))
        total+=h*(PA-elastance(t)*v)/TRUTH;last=t
    return {'name':name,'role':role,'weight':1.,'network':{'hr':60,
        'integrator':'backward_euler','modules':[
            {'type':'Pressure','name':'A','P':PA},
            {'type':'Chamber','name':'H','Ep':.55,'Ea':ea,'activation':'cosine',
             'start':0.,'rise':.2,'fall':.3,'Vinit':4.},
            {'type':'Pressure','name':'B','P':0.},
            {'type':'R','name':'inlet','from':'A','to':'H','R':1.4},
            {'type':'R','name':'outlet','from':'H','to':'B','R':rout}]},
        'grid_s':GRID,'phase_coordinates':['V_H'],
        'bindings':[{'kind':'resistance','component':'inlet','global':'R'}],
        'observations':[{'kind':'initial','step':0,'name':'V_H','unit':'mL','target':v0,'sigma':.1},
                        {'kind':'cycle_transport','step':0,'name':'inlet','unit':'mL','target':total,'sigma':.05}]}


def fixture():
    return {'schema':'eonopt.native-periodic-request.v1',
            'parameters':[{'name':'R','unit':'Pa*s/m^3','lower':UNIT,'upper':4*UNIT,
                           'initial':1.4*UNIT,'scale':'log'}],
            'experiments':[experiment('a','train',.4,3.4),experiment('h','holdout',.75,2.8)],
            'options':{'max_iterations':60,'max_evaluations':60,'gradient_tolerance':1e-8},
            'training_budget':60,'holdout_budget':1}


class JsonDriver(unittest.TestCase):
    def invoke(self,mode,request,raw=None):
        with tempfile.TemporaryDirectory(prefix='periodic request ') as d:
            path=Path(d)/'request.json'
            path.write_text(json.dumps(request) if raw is None else raw,encoding='utf-8')
            return subprocess.run([EXE,mode,path],text=True,capture_output=True,timeout=150)

    def test_validate_and_fit(self):
        request=fixture()
        checked=self.invoke('validate',request)
        self.assertEqual(checked.returncode,0,checked.stderr)
        self.assertEqual(json.loads(checked.stdout)['periodic_model_callbacks'],0)
        result=self.invoke('fit',request)
        self.assertEqual(result.returncode,0,result.stderr)
        v=json.loads(result.stdout)
        self.assertEqual(v['status'],'stationary')
        self.assertLessEqual(v['projected_gradient'],1e-8)
        self.assertAlmostEqual(v['parameters'][0]['value']/UNIT,TRUTH,places=5)
        self.assertEqual(v['parameters'][0]['unit'],'Pa*s/m^3')
        self.assertLess(v['training_objective'],1e-10)
        self.assertLess(v['holdout_objective'],1e-10)
        self.assertGreater(v['training_model_callbacks'],0)
        self.assertLessEqual(v['training_model_callbacks'],60)
        self.assertEqual(v['holdout_model_callbacks'],1)

    def test_physical_prior_and_sample(self):
        request=fixture()
        request['parameters'][0].update(prior_mean=1.8*UNIT,prior_sd=.2*UNIT)
        # Run this new prior case through the real bound task controller;
        # no second fit for audit or GUI delivery.
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
        import native_periodic_task as task
        import gui_task as facade
        import gui_view as gui
        archive=Path(os.environ['EONOPT_NATIVE_PERIODIC_EVIDENCE']).resolve() if 'EONOPT_NATIVE_PERIODIC_EVIDENCE' in os.environ else None
        with tempfile.TemporaryDirectory(prefix='native periodic task ') as d:
            root=Path(d).resolve();path=root/'request.json';path.write_text(json.dumps(request))
            plan=task.preview(path,EXE)
            job=root/'job'
            descriptor=root/'task-descriptor.json'
            descriptor.write_bytes(gui.canonical({'schema':facade.DESCRIPTOR,'kind':'native-periodic',
                'task_id':'native-rc-map','root':str(job),'approval_sha256':plan['task_sha256'],
                'max_total_model_callbacks':request['training_budget']+request['holdout_budget'],
                'request':str(path),'runner':str(EXE),'timeout_seconds':300}))
            before=facade.status(descriptor)
            prepared=facade.operate(descriptor,'prepare',before['status_sha256'])['status']
            self.assertEqual(prepared['allowed_actions'],['run'])
            completed=facade.operate(descriptor,'run',prepared['status_sha256'])['status']
            self.assertTrue(completed['stationary'])
            self.assertEqual(completed['budget']['reserved'],61)
            self.assertEqual(completed['allowed_actions'],['verify','view'])
            self.assertEqual(facade.operate(descriptor,'verify',completed['status_sha256'])['status'],completed)
            delivered=facade.operate(descriptor,'view',completed['status_sha256'])['view']
            state=task.verify(job);self.assertEqual(task.run(job),state)
            v=json.loads((job/'result.json').read_text())
            self.assertEqual(delivered['payload']['result'],v)
            self.assertEqual(delivered['payload']['source']['task_sha256'],plan['task_sha256'])
            # Descriptor contains original trusted local paths, not a portable
            # replay request. Keep it out of the archived numerical evidence.
            descriptor.unlink()
            view_request=root/'view-request.json';view_request.write_bytes(gui.canonical({
                'schema':gui.REQUEST,'kind':'native-periodic','evidence':{'root':'job'}}))
            view=gui.build(view_request,root/'view.json')
            gui.publish(root/'view.json',view)
            self.assertEqual(gui.verify(view_request,root/'view.json'),view)
            self.assertEqual(view['payload']['result'],v)
            self.assertEqual(view,delivered)
            if archive is not None:
                archive.mkdir(exist_ok=False)
                shutil.copytree(root,archive/'fit')
        self.assertEqual(v['status'],'stationary')
        self.assertEqual(v['data_rank'],1)
        self.assertEqual(v['augmented_rank'],1)
        self.assertEqual(v['covariance_status'],'available')
        self.assertGreater(v['physical_covariance'][0][0],0.)
        self.assertAlmostEqual(v['map_objective'],v['training_objective']+v['prior_objective'],places=10)
        x=v['parameters'][0]['value']
        self.assertAlmostEqual(v['prior_residual'][0],(x-1.8*UNIT)/(.2*UNIT),places=10)
        # Independent high-precision affine BE oracle of the original
        # nonzero MAP minimum; the original strict KKT gate is unchanged.
        self.assertLessEqual(v['projected_gradient'],request['options']['gradient_tolerance'])
        self.assertAlmostEqual(x/UNIT,2.1308994364044705,places=7)
        self.assertAlmostEqual(v['map_objective'],1.447394838864409,places=10)
        self.assertLessEqual(v['roundoff_polish_steps'],v['training_model_callbacks'])
        import native_periodic_sample as sample
        import eonopt_run as runner
        with tempfile.TemporaryDirectory(prefix='native periodic sample ') as d:
            root=Path(d);path=root/'request.json';path.write_text(json.dumps(request))
            spec=sample.spec(path,EXE,120)
            self.assertEqual(spec['responses'],['training_objective','training_cost_1'])
            receipt=runner.run(spec,[request['parameters'][0]['initial']],root/'cache')
            self.assertGreater(receipt['responses'][0],0.)
            self.assertEqual(receipt['responses'][0],receipt['responses'][1])
            self.assertTrue(runner.run(spec,[request['parameters'][0]['initial']],root/'cache')['cache_hit'])
            s=json.loads((root/'cache'/receipt['key']/receipt['attempt']/'sample-report.json').read_text())
            self.assertEqual(s['training_model_callbacks'],1)
            self.assertEqual(s['holdout_model_callbacks'],0)
            if archive is not None:
                shutil.copytree(root,archive/'sample')
                identity={'source_sha':os.environ['GITHUB_SHA'],'runner_sha256':spec['identity']['solver_revision'],
                          'task_sha256':plan['task_sha256'],'sample_key':receipt['key']}
                (archive/'identity.json').write_bytes(gui.canonical(identity)+b'\n')
        request['parameters'][0]['prior_sd']=0.
        self.assertNotEqual(self.invoke('validate',request).returncode,0)

    def test_reject_before_fit(self):
        for mutate in (
            lambda r:r.update(holdout_budget=0),
            lambda r:r['parameters'][0].update(unit='mL'),
            lambda r:r['experiments'][0].update(phase_coordinates=['P_H']),
            lambda r:r['experiments'][0].update(grid_s=[.2,.1,1.]),
            lambda r:r['experiments'][0]['bindings'][0].update(component='missing'),
            lambda r:r['experiments'][0]['network']['modules'][3].update(type='Valve'),
            lambda r:r['experiments'][1].update(role='train'),
            lambda r:r['experiments'][0]['observations'][0].update(sigma=0.),
            lambda r:r.update(command=['unexpected']),
        ):
            with self.subTest(mutate=mutate):
                request=copy.deepcopy(fixture());mutate(request)
                result=self.invoke('validate',request)
                self.assertNotEqual(result.returncode,0)
                self.assertEqual(result.stdout,'')
        for raw in ('{"schema":1,"schema":2}',json.dumps(fixture())+' {}'):
            result=self.invoke('validate',None,raw)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual(result.stdout,'')


if __name__=='__main__':
    unittest.main()
