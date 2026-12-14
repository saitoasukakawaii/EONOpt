"""Exercise the unified facade using actual manufactured external execution
and an injected native process, never a historical physical replay."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from test_gui_inverse_plan import fixture as external_fixture, gp, planner
from test_native_periodic_task import fixture as native_fixture
import gui_task as facade
import gui_view as gui
import inverse_task as external
import native_periodic_task as native


class Unified(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix='eonopt unified task ')
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.desc=self.root/'descriptor.json'
        self.job=self.root/'job'

    def put(self,value):
        self.desc.write_bytes(gui.canonical(value))

    def act(self,action,status=None):
        s=facade.status(self.desc) if status is None else status
        return facade.operate(self.desc,action,s['status_sha256'])

    def ext(self,cap=46):
        config,request,_=external_fixture(self.root)
        cfg,req,problem=[self.root/x for x in ('config.json','request.json','problem.json')]
        cfg.write_bytes(gp.canonical(config));req.write_bytes(gp.canonical(request))
        plan=planner.from_files(cfg,req);gp.publish(problem,plan['problem'])
        value={'schema':facade.DESCRIPTOR,'kind':'inverse-task','task_id':'ext','root':str(self.job),
               'approval_sha256':plan['plan_sha256'],'max_total_model_callbacks':cap,
               'config':str(cfg),'request':str(req),'problem':str(problem)}
        self.put(value)
        return value

    def nat(self):
        req,result=native_fixture()
        request=self.root/'native.json';request.write_bytes(gui.canonical(req))
        exe=self.root/'runner';exe.write_bytes(b'fixture')
        self.calls=[]
        def process(args,**kw):
            self.calls.append(args[1])
            if args[1]=='validate':
                return subprocess.CompletedProcess(args,0,stdout=gui.canonical({
                    'schema':result['schema'],'status':'validated_configuration',
                    'periodic_model_callbacks':0,'training_budget':5,'holdout_budget':1}))
            kw['stdout'].write(gui.canonical(result))
            return subprocess.CompletedProcess(args,0)
        ctx=patch.object(native.subprocess,'run',side_effect=process)
        ctx.start();self.addCleanup(ctx.stop)
        approval=native.preview(request,exe)['task_sha256']
        value={'schema':facade.DESCRIPTOR,'kind':'native-periodic','task_id':'nat','root':str(self.job),
               'approval_sha256':approval,'max_total_model_callbacks':6,
               'request':str(request),'runner':str(exe),'timeout_seconds':300}
        self.put(value)
        return value

    def test_actual_external_and_stale_action(self):
        self.ext()
        initial=facade.status(self.desc)
        self.assertEqual(initial['allowed_actions'],['prepare'])
        self.assertFalse(self.job.exists())
        prepared=self.act('prepare')['status']
        self.assertEqual(prepared['allowed_actions'],['run'])
        self.assertEqual(prepared['budget']['per_attempt'],46)
        self.assertFalse((self.job/'run').exists())
        with self.assertRaisesRegex(ValueError,'stale task status'):
            self.act('run',initial)
        self.assertEqual(facade.status(self.desc),prepared)
        done=self.act('run')['status']
        self.assertTrue(done['stationary'])
        self.assertEqual(done['budget']['reserved'],46)
        self.assertEqual(done['budget']['remaining'],0)
        before=(self.job/'state.json').read_bytes()
        with patch.object(external,'execute',side_effect=AssertionError('unexpected dispatch')):
            self.assertEqual(self.act('verify')['status'],done)
            result=self.act('view')
            self.assertEqual(result['view']['kind'],'inverse-task')
            self.assertEqual(result['view']['payload']['source']['task_sha256'],done['task_sha256'])
            self.assertEqual(result['result_sha256'],external.digest({k:v for k,v in result.items() if k!='result_sha256'}))
            with self.assertRaisesRegex(ValueError,'blocks requested action'):
                self.act('run')
        self.assertEqual((self.job/'state.json').read_bytes(),before)
        self.assertNotIn(str(self.root),gui.canonical(done).decode())

    def test_native_one_attempt_and_no_dispatch_after_audit(self):
        self.nat()
        self.act('prepare')
        done=self.act('run')['status']
        self.assertEqual(done['budget'],{'per_attempt':6,'cap':6,'reserved':6,'remaining':0,'can_reserve':False})
        self.assertTrue(done['stationary'])
        self.assertEqual(self.act('verify')['status'],done)
        self.assertEqual(self.act('view')['view']['kind'],'native-periodic')
        with self.assertRaisesRegex(ValueError,'blocks requested action'):
            self.act('retry')
        self.assertEqual(self.calls.count('fit'),1)
        (self.job/'result.json').write_bytes(b'{}')
        self.assertEqual(facade.status(self.desc)['status'],'evidence_changed')
        self.assertEqual(facade.status(self.desc)['allowed_actions'],[])
        self.assertEqual(self.calls.count('fit'),1)

    def test_failed_native_audit_recovers_without_second_fit(self):
        self.nat();self.act('prepare')
        with patch.object(native.auditor,'audit',side_effect=ValueError('injected audit failure')):
            with self.assertRaisesRegex(ValueError,'injected audit failure'):
                self.act('run')
        failed=facade.status(self.desc)
        self.assertEqual(failed['allowed_actions'],['recover-audit'])
        self.assertEqual(failed['budget']['remaining'],0)
        fixed=self.act('recover-audit')['status']
        self.assertEqual(fixed['status'],'audited')
        self.assertEqual(fixed['budget'],failed['budget'])
        self.assertEqual(fixed['attempt'],failed['attempt'])
        self.assertEqual(self.calls.count('fit'),1)

    def test_explicit_external_retry_and_cap(self):
        self.ext(cap=92);self.act('prepare')
        with patch.object(external,'execute',side_effect=ValueError('injected execution failure')):
            with self.assertRaisesRegex(ValueError,'injected execution failure'):
                self.act('run')
        failed=facade.status(self.desc)
        self.assertEqual(failed['allowed_actions'],['retry'])
        self.assertEqual(failed['budget']['reserved'],46)
        with self.assertRaisesRegex(ValueError,'blocks requested action'):
            self.act('run')
        done=self.act('retry')['status']
        self.assertEqual(done['attempt'],2)
        self.assertEqual(done['budget']['remaining'],0)

    def test_approval_alias_and_adapter_lock(self):
        value=self.ext()
        before=facade.status(self.desc)
        self.put(dict(value,approval_sha256='0'*64))
        with self.assertRaisesRegex(ValueError,'stale'):
            self.act('prepare',before)
        with self.assertRaisesRegex(ValueError,'approved plan digest'):
            self.act('prepare')
        self.assertFalse(self.job.exists())
        self.put(value)
        with facade.adapter_lock(facade.descriptor(self.desc)):
            self.assertEqual(facade.status(self.desc)['status'],'locked')
            with self.assertRaisesRegex(RuntimeError,'adapter locked'):
                self.act('prepare')
        self.assertFalse(self.job.exists())
        self.put(dict(value,command=['forbidden']))
        with self.assertRaisesRegex(ValueError,'invalid task descriptor'):
            facade.status(self.desc)
        self.put(dict(value,root=str(self.root)))
        with self.assertRaisesRegex(ValueError,'aliases'):
            facade.status(self.desc)


if __name__=='__main__':
    unittest.main()
