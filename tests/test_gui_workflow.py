"""No-dispatch qualification of workflow aggregation and heterogeneous model maps."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import gui_workflow as workflow
import gui_model_map as mapping
import gui_view as gui
import gui_parameters as gp
import gui_inverse_plan as planner


class WorkflowTests(unittest.TestCase):
    def test_invalid_late_entry_does_not_start_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'job').mkdir()
            request, output = root/'workflow.json', root/'result.json'
            child = dict(schema=gui.REQUEST, kind='inverse-task', evidence={'root':'job'})
            (root/'child.json').write_bytes(gui.canonical(child))
            first = dict(model_id='a', case_id='fit', kind='inverse-task',
                         request='child.json', expected_envelope_sha256='0'*64)
            second = dict(first, model_id='b')
            for last, error in ((first, 'duplicate'), (dict(second, request='workflow.json'), 'alias'),
                                (dict(second, expected_envelope_sha256=1), 'digest'),
                                (dict(second, expected_envelope_sha256='x'*64), 'digest'),
                                (dict(second, kind='profile-regions'), 'provider mismatch')):
                with self.subTest(last=last), patch.object(gui, 'audit_payload') as audit:
                    request.write_bytes(gui.canonical(dict(schema=workflow.REQUEST, entries=[first,last])))
                    with self.assertRaisesRegex(ValueError, error):
                        workflow.build(request, output)
                    audit.assert_not_called()
                    self.assertFalse(output.exists())

    def test_all_providers_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            entries = []
            payloads = {}
            for kind, (_, schema) in gui.PROVIDERS.items():
                raw = {'schema': schema, 'qualification':'fixture', 'scope':'test only', 'values':[1,2]}
                payloads[kind] = dict(raw, view_sha256=gui.digest(raw))
                name = kind+'.json'
                (root/name).write_bytes(b'{}')
                entries.append({'model_id':'model', 'case_id':kind, 'kind':kind, 'request':name,
                                'expected_envelope_sha256':gui.envelope(kind,payloads[kind])['envelope_sha256']})
            request, output = root/'request.json', root/'workflow.json'
            raw = {'schema':workflow.REQUEST,'entries':entries}
            request.write_bytes(gui.canonical(raw))
            with patch.object(gui,'resolve_request',side_effect=lambda p,o:(p.stem,{})), \
                 patch.object(gui,'audit_payload',side_effect=lambda kind,args:payloads[kind]) as audit:
                result = workflow.build(request,output)
                self.assertEqual([e['envelope']['payload'] for e in result['entries']],list(payloads.values()))
                gui.publish(output,result)
                self.assertEqual(workflow.verify(request,output),result)
                self.assertEqual(audit.call_count,2*len(gui.PROVIDERS))
                with self.assertRaises(FileExistsError):
                    gui.publish(output,result)
                forged = copy.deepcopy(result)
                forged['entries'].reverse()
                forged['workflow_sha256'] = gui.digest({k:v for k,v in forged.items() if k!='workflow_sha256'})
                output.write_bytes(gui.canonical(forged))
                with self.assertRaisesRegex(ValueError,'recomputed'):
                    workflow.verify(request,output)
                raw['entries'][0]['expected_envelope_sha256']='0'*64
                request.write_bytes(gui.canonical(raw))
                with self.assertRaisesRegex(ValueError,'approved child'):
                    workflow.build(request,output)


class MapTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.cfg={'schema':gp.CONFIG,'parameters':[
            {'name':'R','quantity':'resistance','unit':'mmHg*s/mL','solver_unit':'Pa*s/m^3',
             'lower':.5,'upper':2.,'initial':1.,'scale':'log'},
            {'name':'C','quantity':'compliance','unit':'mL/mmHg','solver_unit':'m^3/Pa',
             'lower':.5,'upper':2.,'initial':1.,'scale':'linear'}],
            'responses':[{'name':'pressure','quantity':'pressure','unit':'mmHg','solver_unit':'Pa'}]}
        self.request={'schema':mapping.REQUEST,'global_config':self.cfg,'experiments':[]}
        for name,role,local in [('a','train',['r']),('b','train',['c']),('h','holdout',['r','c'])]:
            spec={'parameters':local,'responses':['p'],'deterministic':True,'command':['not-executed'],
                  'identity':{'solver_revision':'s','configuration_id':name,'data_id':name,
                              'environment_id':'test','seed':1}}
            raw=gp.canonical(spec)
            (self.root/(name+'.json')).write_bytes(raw)
            self.request['experiments'].append({'name':name,'model_id':name,'role':role,
                'spec':name+'.json','spec_sha256':planner.sha(raw),'parameters':[
                    {'name':n,'global':n.upper(),'unit':'mmHg*s/mL' if n=='r' else 'mL/mmHg'} for n in local],
                'responses':[{'name':'p','global':'pressure','unit':'Pa','observation_unit':'kPa',
                              'value':12.,'sigma':.2}]})

    def test_shared_subset_units_and_log(self):
        value=mapping.compile_map(self.request,self.root)
        self.assertEqual(value['experiments'][0]['parameters'][0]['scale'],'log')
        self.assertAlmostEqual(value['experiments'][0]['parameters'][0]['values']['initial'],1.)
        self.assertEqual(value['experiments'][2]['responses'][0]['observed'],12000.)
        self.assertEqual(value['experiments'][2]['responses'][0]['sigma'],200.)
        self.assertEqual(value,mapping.compile_map(self.request,self.root))
        self.assertNotIn('not-executed',gp.canonical(value).decode())

    def test_incompatible_and_holdout_only(self):
        self.request['experiments'][0]['parameters'][0]['unit']='Pa'
        with self.assertRaisesRegex(ValueError,'incompatible unit'):
            mapping.compile_map(self.request,self.root)
        self.request['experiments'][0]['parameters'][0]['unit']='mmHg*s/mL'
        self.request['experiments'][1]['role']='holdout'
        with self.assertRaisesRegex(ValueError,'absent from training'):
            mapping.compile_map(self.request,self.root)

    def test_spec_bytes_and_order(self):
        path=self.root/'a.json'
        raw=path.read_bytes()
        path.write_bytes(raw+b'\n')
        with self.assertRaisesRegex(ValueError,'spec bytes changed'):
            mapping.compile_map(self.request,self.root)
        path.write_bytes(raw)
        self.request['experiments'][2]['parameters'].reverse()
        with self.assertRaisesRegex(ValueError,'layout mismatch'):
            mapping.compile_map(self.request,self.root)


if __name__ == '__main__':
    unittest.main()
