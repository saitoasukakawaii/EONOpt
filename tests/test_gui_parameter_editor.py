import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import gui_parameter_editor as editor
import gui_parameters as gp


def fixture():
    return {'schema': gp.CONFIG, 'parameters': [
        {'name':'R', 'quantity':'resistance', 'unit':'mmHg*s/mL', 'solver_unit':'Pa*s/m^3',
         'lower':.5, 'upper':2., 'initial':1., 'scale':'linear', 'prior_mean':1.2, 'prior_sd':.3},
        {'name':'C', 'quantity':'compliance', 'unit':'mL/mmHg', 'solver_unit':'m^3/Pa',
         'lower':.1, 'upper':3., 'initial':1., 'scale':'linear'}],
        'responses':[{'name':'pressure','quantity':'pressure','unit':'mmHg','solver_unit':'Pa'}],
        'observations':[{'name':'train','role':'train','responses':[
            {'name':'pressure','unit':'kPa','value':12.,'sigma':.3}]}]}


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.config = fixture()
        self.models = [{'parameters':['R','C'],'responses':['pressure'],'command':['never-run']}]
        self.original = gp.compile_config(self.config, self.models)

    def req(self, *edits):
        return {'schema':editor.REQUEST,'base_contract_sha256':self.original['contract_sha256'],'edits':list(edits)}

    def apply(self, *edits):
        return editor.apply(self.config, self.req(*edits), self.models)

    def test_unit_only_preserves_physical_values_and_layout(self):
        old = copy.deepcopy(self.config)
        result = self.apply({'kind':'parameter','name':'R','changes':{'unit':'Pa*s/m^3'}},
                            {'kind':'response','name':'pressure','changes':{'unit':'Pa'}},
                            {'kind':'observation','group':'train','name':'pressure','changes':{'unit':'mmHg'}})
        contract = result['contract']
        self.assertEqual(self.config, old)
        self.assertEqual([p['name'] for p in contract['parameters']], ['R','C'])
        self.assertEqual(contract['collection_outputs'], self.original['collection_outputs'])
        for k,v in self.original['parameters'][0]['solver_values'].items():
            self.assertAlmostEqual(contract['parameters'][0]['solver_values'][k]/v, 1., places=13)
        self.assertAlmostEqual(contract['observations'][0]['observed'][0],12000.,places=8)
        self.assertAlmostEqual(contract['observations'][0]['sigma'][0],300.,places=8)
        self.assertEqual(contract['observations'][0]['role'], 'train')
        self.assertNotIn('never-run', gp.canonical(result).decode('ascii'))

    def test_combined_value_and_unit_edit(self):
        result = self.apply({'kind':'parameter','name':'R','changes':{'unit':'Pa*s/m^3','initial':150000000.}},
                            {'kind':'observation','group':'train','name':'pressure','changes':{'unit':'Pa','value':14000.}})
        r = result['contract']['parameters'][0]['solver_values']
        self.assertEqual(r['initial'],150000000.)
        self.assertAlmostEqual(r['prior_mean'],159986400.)
        self.assertEqual(result['contract']['observations'][0]['observed'],[14000.])
        self.assertEqual(result['contract']['observations'][0]['sigma'],[300.])

    def test_prior_and_scale(self):
        x = self.apply({'kind':'parameter','name':'C','changes':{'prior':{'mean':1.,'sd':.2}}})
        self.assertIsNotNone(x['contract']['legacy_inverse_parameters'])
        x = self.apply({'kind':'parameter','name':'R','changes':{'prior':None,'scale':'log'}})
        self.assertIsNone(x['contract']['legacy_inverse_parameters'])
        self.assertNotIn('prior_sd',x['config']['parameters'][0])

    def test_stale_configuration_and_model(self):
        req = self.req({'kind':'parameter','name':'R','changes':{'initial':1.1}})
        cfg = copy.deepcopy(self.config);cfg['parameters'][0]['initial']=1.2
        with self.assertRaisesRegex(ValueError,'stale'):
            editor.apply(cfg,req,self.models)
        changed = copy.deepcopy(self.models);changed[0]['command']=['changed']
        with self.assertRaisesRegex(ValueError,'stale'):
            editor.apply(self.config,req,changed)

    def test_invalid_or_duplicate_edits_no_mutation(self):
        original = gp.canonical(self.config)
        good = {'kind':'parameter','name':'R','changes':{'initial':1.1}}
        cases = [(good,good),
                 (good,{'kind':'parameter','name':'C','changes':{'lower':4.}}),
                 ({'kind':'parameter','name':'R','changes':{'solver_unit':'Pa'}},),
                 ({'kind':'parameter','name':'R','changes':{'unit':'mL'}},),
                 ({'kind':'observation','name':'pressure','group':'train','changes':{'sigma':0.}},),
                 ({'kind':'response','name':'unknown','changes':{'unit':'Pa'}},)]
        for edits in cases:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                self.apply(*edits)
            self.assertEqual(gp.canonical(self.config), original)

    def test_cli_preview_apply_verify_and_tampering(self):
        with tempfile.TemporaryDirectory(prefix='editor test ') as folder:
            root=Path(folder); cfg,req,spec,dest=[root/x for x in ('config.json','request.json','spec.json','edit.json')]
            cfg.write_bytes(gp.canonical(self.config));spec.write_bytes(gp.canonical(self.models[0]))
            req.write_bytes(gp.canonical(self.req({'kind':'parameter','name':'R','changes':{'initial':1.1}})))
            def run(command, output=dest):
                args=[sys.executable,'-E','-s',editor.__file__,command,'--config',str(cfg),'--request',str(req),
                      '--model-spec',str(spec)]
                if command!='preview': args+=['--result',str(output)]
                return subprocess.run(args,capture_output=True,text=True,cwd=root)
            p=run('preview');self.assertEqual(p.returncode,0,p.stderr);self.assertFalse(dest.exists())
            p=run('apply');self.assertEqual(p.returncode,0,p.stderr)
            old=dest.read_bytes();self.assertEqual(run('verify').returncode,0)
            self.assertNotEqual(run('apply').returncode,0);self.assertEqual(dest.read_bytes(),old)
            self.assertNotEqual(run('apply',cfg).returncode,0)
            bad=gp.read(dest);bad['config']['parameters'][0]['initial']=1.8
            bad.pop('edit_sha256');bad['edit_sha256']=gp.digest(bad);dest.write_bytes(gp.canonical(bad))
            self.assertNotEqual(run('verify').returncode,0)
            dest.write_bytes(old);req.write_text('{"schema":1,"schema":2}',encoding='ascii')
            self.assertNotEqual(run('verify').returncode,0);self.assertEqual(dest.read_bytes(),old)


if __name__ == '__main__':
    unittest.main()
