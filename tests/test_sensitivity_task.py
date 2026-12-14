"""Small manufactured models through persistent sensitivity tasks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import collect_design_responses as collection
import design_receipts as dr
import local_sensitivity as local
import eonopt_run as runner
import sensitivity_task as task
import gui_task as facade

CLI=Path(sys.argv.pop(1)).resolve(strict=True) if len(sys.argv)>1 else None
SPACE=b'x 0 1 linear\ny 0 1 linear\n'
WORKER="""import json
from pathlib import Path
p=json.loads(Path('parameters.json').read_text())
Path('responses.json').write_text(json.dumps({'responses':[p['x']-2*p['y'], -3*p['x']+4*p['y']]}))
"""


@unittest.skipIf(CLI is None,'native CLI required')
class Persistent(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix='eonopt sensitivity task ')
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name).resolve()
        self.root=self.path/'job'
        self.config=self.path/'config.json'

    def setup_task(self,method='morris',extra=0,size=4,prepare=True):
        space=self.path/'space.txt';space.write_bytes(SPACE)
        worker=self.path/'worker.py';worker.write_text(WORKER,encoding='utf-8')
        m=dr.create_manifest(CLI,SPACE,method,2,17,4 if method=='morris' else None)
        spec={'parameters':['x','y'],'responses':['pressure','flow'],'deterministic':True,
              'command':[sys.executable,'worker.py'],'inputs':{'worker.py':str(worker)},
              'identity':{'solver_revision':'manufactured-v1','configuration_id':'linear',
                          'data_id':'synthetic','environment_id':'test','seed':17}}
        evaluation,_,_=local.evaluation_identity(spec,m)
        plan=collection.make_plan(m,[{'name':'pressure','unit':'Pa'},{'name':'flow','unit':'m3/s'}],evaluation)
        paths={'space':str(space),'cli':str(CLI)}
        for name,value in [('manifest',m),('plan',plan),('spec',spec)]:
            p=self.path/(name+'.json');dr.atomic_json(p,value);paths[name]=str(p)
        cfg={'schema':task.CONFIG,'task_id':'test','workers':2,'batch_size':size,
             'max_total_row_requests':len(m['row_ids'])+extra,**paths}
        dr.atomic_json(self.config,cfg)
        approval=task.preview(self.config)
        with self.assertRaisesRegex(ValueError,'approved task digest'):
            task.prepare(self.config,self.root,'0'*64)
        self.assertFalse(self.root.exists())
        if prepare:
            task.prepare(self.config,self.root,approval['task_sha256'])
        self.approval=approval
        return m,worker

    def action(self,name,index=None,old=None):
        s=task.status(self.root) if old is None else old
        return task.operate(self.root,name,s['status_sha256'],index)

    def attempts(self):
        return len(list((self.root/'cache').glob('*/attempt-*')))

    def finish(self):
        while True:
            s=task.status(self.root)
            if s['status']=='ready_to_finalize':
                return s
            batch=next(x for x in s['pending_batches'] if x['can_reserve'])
            self.action('run-batch',batch['index'])

    def test_morris_persistent_delivery_and_stale_action(self):
        m,_=self.setup_task()
        old=task.status(self.root)
        self.action('run-batch',0)
        self.assertGreater(task.status(self.root)['accepted_rows'],0)
        with self.assertRaisesRegex(ValueError,'stale campaign'):
            self.action('run-batch',1,old)
        self.finish()
        before=self.attempts()
        with patch.object(runner,'run',side_effect=AssertionError('unexpected physical dispatch')):
            result=self.action('finalize')
            state=result['status']
            self.assertEqual(state['status'],'finalized')
            self.assertEqual(state['budget']['reserved'],len(m['row_ids']))
            self.assertEqual(state['budget']['remaining'],0)
            self.assertEqual(self.action('verify')['status'],state)
            self.assertEqual(self.action('view')['payload'],result['payload'])
            self.assertEqual(result['payload']['kind'],'sensitivity')
            values=result['payload']['payload']['outputs'][0]['series']
            mean=next(x['values'] for x in values if x['statistic']=='mean')
            self.assertAlmostEqual(mean[0]['native'],1.,places=10)
            self.assertAlmostEqual(mean[1]['native'],-2.,places=10)
            self.assertEqual(self.attempts(),before)
            (self.root/'delivery.json').write_text('{}')
            self.assertEqual(task.status(self.root)['status'],'evidence_changed')
            self.assertEqual(task.status(self.root)['allowed_actions'],[])

    def test_partial_failure_retry_conservatively_reserved(self):
        m,_=self.setup_task('sobol',extra=8,size=8)
        with patch.object(runner,'run',side_effect=RuntimeError('injected failure')):
            a=self.action('run-batch',0)
        self.assertEqual(a['status']['status'],'batch_failed')
        self.assertEqual(a['status']['budget']['reserved'],8)
        self.assertEqual(a['status']['accepted_rows'],0)
        self.assertEqual(a['status']['allowed_actions'],['run-batch'])
        self.finish()
        self.assertEqual(task.status(self.root)['budget']['reserved'],16)
        self.assertEqual(task.status(self.root)['accepted_rows'],len(m['row_ids']))
        result=self.action('finalize')
        self.assertEqual(result['status']['status'],'finalized')
        self.assertEqual(result['payload']['payload']['design']['method'],'sobol')

    def test_exhausted_budget_and_source_drift(self):
        _,worker=self.setup_task(size=6)
        with patch.object(runner,'run',side_effect=RuntimeError('injected failure')):
            self.action('run-batch',0)
        self.assertEqual(task.status(self.root)['budget']['remaining'],0)
        self.assertEqual(task.status(self.root)['allowed_actions'],[])
        with self.assertRaisesRegex(ValueError,'state or budget'):
            self.action('run-batch',0)
        worker.write_text(WORKER+'\n# changed runtime\n')
        self.assertEqual(self.attempts(),0)

    def test_interrupted_after_all_rows_can_finalize_without_dispatch(self):
        self.setup_task(size=6)
        self.finish()
        frozen=task.storage.read(self.root/'task.json')
        state=task.storage.read(self.root/'state.json')
        task.storage.write(self.root/'state.json',task.sealed_state(frozen,'running',
            state['attempt'],state['reserved_row_requests'],batch_index=0))
        before=self.attempts()
        s=task.status(self.root)
        self.assertEqual(s['status'],'ready_to_finalize')
        self.assertEqual(s['allowed_actions'],['finalize'])
        with patch.object(runner,'run',side_effect=AssertionError('unexpected dispatch')):
            result=self.action('finalize')
            self.assertEqual(result['status']['status'],'finalized')
            self.assertEqual(self.attempts(),before)

    def test_unified_gui_sensitivity_lifecycle(self):
        m,_=self.setup_task('morris',extra=4,prepare=False)
        descriptor=self.path/'gui-descriptor.json'
        cfg=task.storage.read(self.config)
        d={'schema':facade.DESCRIPTOR,'kind':'local-sensitivity','task_id':'test',
           'root':str(self.root),'config':str(self.config),'approval_sha256':self.approval['task_sha256'],
           'max_total_row_requests':cfg['max_total_row_requests']}
        descriptor.write_bytes(facade.gui.canonical(d))
        def act(action,index=None,old=None):
            s=facade.status(descriptor) if old is None else old
            return facade.operate(descriptor,action,s['status_sha256'],index)
        before=facade.status(descriptor)
        self.assertEqual(before['allowed_actions'],['prepare'])
        self.assertEqual(before['budget']['unit'],'row_requests')
        self.assertIsNone(before['stationary'])
        self.assertFalse(self.root.exists())
        # Wrong approval or cross-kind budget never creates a task.
        descriptor.write_bytes(facade.gui.canonical(dict(d,approval_sha256='0'*64)))
        with self.assertRaisesRegex(ValueError,'approved task digest'):
            act('prepare')
        self.assertFalse(self.root.exists())
        descriptor.write_bytes(facade.gui.canonical(dict(d,max_total_model_callbacks=10)))
        with self.assertRaisesRegex(ValueError,'invalid task descriptor'):
            facade.status(descriptor)
        descriptor.write_bytes(facade.gui.canonical(d))
        prepared=act('prepare')['status']
        self.assertEqual(prepared['allowed_actions'],['run-batch'])
        self.assertEqual(prepared['progress']['expected_rows'],len(m['row_ids']))
        with self.assertRaisesRegex(ValueError,'stale task status'):
            act('run-batch',0,before)
        for invalid in (None,True,-1):
            with self.assertRaisesRegex(ValueError,'invalid action'):
                act('run-batch',invalid)
        with self.assertRaisesRegex(ValueError,'blocks requested action'):
            act('run')
        with facade.adapter_lock(facade.descriptor(descriptor)):
            self.assertEqual(facade.status(descriptor)['status'],'locked')
            self.assertEqual(facade.status(descriptor)['allowed_actions'],[])
        with patch.object(runner,'run',side_effect=RuntimeError('injected worker failure')):
            failed=act('run-batch',0)
        self.assertEqual(failed['status']['status'],'batch_failed')
        self.assertEqual(failed['status']['budget']['reserved'],4)
        self.assertFalse(failed['batch_report']['complete'])
        self.assertEqual(failed['status']['progress']['accepted_rows'],0)
        # Explicitly retry the same missing interval, then the next.
        first=act('run-batch',0)
        self.assertTrue(first['batch_report']['complete'])
        self.assertEqual(first['status']['progress']['accepted_rows'],4)
        with self.assertRaisesRegex(ValueError,'stale task status'):
            act('run-batch',1,prepared)
        self.assertEqual(act('run-batch',1)['status']['status'],'ready_to_finalize')
        saved=self.attempts()
        with patch.object(runner,'run',side_effect=AssertionError('unexpected physical dispatch')):
            finalized=act('finalize')
            s=finalized['status']
            self.assertEqual(s['status'],'finalized')
            self.assertEqual(s['budget']['remaining'],0)
            self.assertEqual(s['budget']['reserved'],len(m['row_ids'])+4)
            self.assertEqual(act('verify')['status'],s)
            self.assertEqual(act('view')['view'],finalized['view'])
            self.assertEqual(finalized['view']['kind'],'sensitivity')
            self.assertIsNone(s['stationary'])
            self.assertEqual(self.attempts(),saved)
            self.assertNotIn(str(self.path),facade.gui.canonical(s).decode())
        original=self.config.read_bytes()
        self.config.write_bytes(original+b'\n')
        with self.assertRaisesRegex(ValueError,'prepared sensitivity task differs'):
            facade.status(descriptor)
        self.config.write_bytes(original)
        (self.root/'delivery.json').write_text('{}')
        self.assertEqual(facade.status(descriptor)['status'],'evidence_changed')
        self.assertEqual(facade.status(descriptor)['allowed_actions'],[])

    def test_runtime_drift_rejected_before_reservation(self):
        _,worker=self.setup_task()
        before=(self.root/'state.json').read_bytes()
        worker.write_text(WORKER+'\n# changed runtime\n')
        with self.assertRaisesRegex(ValueError,'evaluation runtime changed'):
            self.action('run-batch',0)
        self.assertEqual((self.root/'state.json').read_bytes(),before)
        self.assertEqual(self.attempts(),0)


if __name__=='__main__':
    unittest.main()
