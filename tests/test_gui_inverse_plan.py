import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import gui_inverse_plan as planner
import gui_parameters as gp


def fixture(root):
    root = Path(root)
    script = root/'model.py'
    script.write_text("import json,sys\nx=json.load(open('parameters.json'))['gain']\n"
                      "json.dump({'responses':[x*float(sys.argv[1])]},open('responses.json','w'))\n", encoding='utf-8')
    config = {'schema':gp.CONFIG, 'parameters':[
        {'name':'gain','quantity':'dimensionless','unit':'%','solver_unit':'1',
         'lower':50.,'upper':200.,'initial':100.,'scale':'linear','prior_mean':100.,'prior_sd':200.}],
        'responses':[{'name':'pressure','quantity':'pressure','unit':'mmHg','solver_unit':'Pa'}],
        'observations':[]}
    models, bindings = [], []
    for role, factor in [('train',2000),('holdout',3000)]:
        model = {'parameters':['gain'],'responses':['pressure'],'deterministic':True,
                 'command':[sys.executable,'model.py',str(factor)],'inputs':{'model.py':str(script.resolve())},
                 'identity':{'solver_revision':'gui-plan-linear-v1','configuration_id':role,'data_id':role,
                             'environment_id':'test','seed':1}}
        path = root/(role+'.json')
        path.write_bytes(gp.canonical(model)+b'\n')
        config['observations'].append({'name':role,'role':role,'responses':[
            {'name':'pressure','unit':'kPa','value':1.4*factor/1000.,'sigma':.1}]})
        models.append(model)
        bindings.append({'name':role,'spec':path.name,'spec_sha256':planner.sha(path.read_bytes())})
    contract = gp.compile_config(config,models)
    request = {'schema':planner.REQUEST,'base_contract_sha256':contract['contract_sha256'],
               'bindings':bindings[::-1], 'options':{'budget':40,'iterations':10,'fd_step':.0001,
               'gradient_tolerance':1e-6},'max_model_callbacks':46}
    return config,request,models


class PlanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='eonopt inverse plan ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config,self.request,self.models = fixture(self.root)

    def assemble(self):
        return planner.assemble(self.config,self.request,self.root)

    def rebind(self, name, model):
        path=self.root/(name+'.json')
        path.write_bytes(gp.canonical(model)+b'\n')
        next(b for b in self.request['bindings'] if b['name']==name)['spec_sha256']=planner.sha(path.read_bytes())

    def test_converted_problem_and_budget(self):
        p=self.assemble()
        self.assertEqual(p['problem']['schema'],1)
        self.assertEqual(p['problem']['parameters'],[{'name':'gain','lower':.5,'upper':2.,'initial':1.,
                         'prior_mean':1.,'prior_sd':2.}])
        self.assertEqual([e['role'] for e in p['problem']['experiments']],['train','holdout'])
        self.assertEqual(p['problem']['experiments'][0]['observed'],[2800.])
        self.assertEqual(p['problem']['experiments'][1]['observed'],[4200.])
        self.assertEqual(p['problem']['experiments'][0]['sigma'],[100.])
        self.assertEqual(p['max_declared_model_callbacks'],46)
        self.assertEqual(p['problem_sha256'],planner.sha(gp.canonical(p['problem'])+b'\n'))
        self.assertEqual(p['plan_sha256'],gp.digest({k:v for k,v in p.items() if k!='plan_sha256'}))
        self.assertNotIn('command',gp.canonical(p).decode())
        self.assertEqual(p,self.assemble())

    def test_budget_and_options(self):
        self.request['max_model_callbacks']=45
        with self.assertRaisesRegex(ValueError,'cap exceeded'):
            self.assemble()
        self.request['max_model_callbacks']=46
        for k,v in [('budget',True),('iterations',1001),('fd_step',0.),('gradient_tolerance',1.)]:
            old=self.request['options'][k];self.request['options'][k]=v
            with self.assertRaisesRegex(ValueError,'inverse limits'):
                self.assemble()
            self.request['options'][k]=old

    def test_incompatible_parameters_and_roles(self):
        old=copy.deepcopy(self.config)
        self.config['parameters'][0]['scale']='log'
        with self.assertRaisesRegex(ValueError,'legacy inverse'):
            self.assemble()
        self.config=copy.deepcopy(old)
        self.config['parameters'][0].pop('prior_sd');self.config['parameters'][0].pop('prior_mean')
        with self.assertRaisesRegex(ValueError,'legacy inverse'):
            self.assemble()
        self.config=old
        self.config['observations'][1]['role']='train'
        with self.assertRaisesRegex(ValueError,'held-out'):
            self.assemble()

    def test_duplicate_and_foreign_bindings(self):
        self.request['bindings'][0]['name']='train'
        with self.assertRaisesRegex(ValueError,'duplicate binding'):
            self.assemble()
        self.request['bindings'][0]['name']='unknown'
        with self.assertRaisesRegex(ValueError,'foreign'):
            self.assemble()
        self.request['bindings'][0]['name']='holdout'
        self.request['bindings'][0]['spec']='train.json'
        self.request['bindings'][0]['spec_sha256']=self.request['bindings'][1]['spec_sha256']
        with self.assertRaisesRegex(ValueError,'duplicate or invalid model spec'):
            self.assemble()

    def test_stale_configuration_and_exact_spec_bytes(self):
        self.config['parameters'][0]['initial']=110.
        with self.assertRaisesRegex(ValueError,'stale base'):
            self.assemble()
        self.config['parameters'][0]['initial']=100.
        path=self.root/'train.json';path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'spec bytes changed'):
            self.assemble()
        self.rebind('train',self.models[0])
        changed=copy.deepcopy(self.models[0]);changed['command'][-1]='2001'
        self.rebind('train',changed)
        with self.assertRaisesRegex(ValueError,'stale base'):
            self.assemble()

    def test_model_layout_identity_and_determinism(self):
        bad=copy.deepcopy(self.models[1]);bad['identity']=self.models[0]['identity']
        self.rebind('holdout',bad)
        with self.assertRaisesRegex(ValueError,'duplicate experiment identity'):
            self.assemble()
        bad=copy.deepcopy(self.models[1]);bad['deterministic']=False
        self.rebind('holdout',bad)
        with self.assertRaisesRegex(ValueError,'deterministic'):
            self.assemble()
        bad=copy.deepcopy(self.models[1]);bad['responses']=['wrong']
        self.rebind('holdout',bad)
        with self.assertRaisesRegex(ValueError,'order mismatch'):
            self.assemble()

    def test_cli_preview_build_verify_and_no_clobber(self):
        cfg,req,problem=[self.root/x for x in ('config.json','request.json','problem.json')]
        cfg.write_bytes(gp.canonical(self.config));req.write_bytes(gp.canonical(self.request))
        def run(command,dest=problem):
            args=[sys.executable,'-E','-s',planner.__file__,command,'--config',str(cfg),'--request',str(req)]
            if command!='preview':args+=['--problem',str(dest)]
            return subprocess.run(args,capture_output=True,text=True,cwd=self.root)
        self.assertEqual(run('preview').returncode,0);self.assertFalse(problem.exists())
        result=run('build');self.assertEqual(result.returncode,0,result.stderr)
        old=problem.read_bytes();self.assertEqual(run('verify').returncode,0)
        self.assertNotEqual(run('build').returncode,0);self.assertEqual(problem.read_bytes(),old)
        self.assertNotEqual(run('build',cfg).returncode,0)
        self.assertNotEqual(run('build',self.root/'train.json').returncode,0)
        changed=gp.read(problem);changed['experiments'][0]['sigma']=[1.]
        problem.write_bytes(gp.canonical(changed)+b'\n')
        self.assertNotEqual(run('verify').returncode,0)
        problem.write_bytes(old)
        req.write_text('{"schema":1,"schema":2}',encoding='ascii')
        self.assertNotEqual(run('verify').returncode,0);self.assertEqual(problem.read_bytes(),old)


if __name__ == '__main__':
    unittest.main()
