"""Qualification replay provenance checks; no model execution."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qualification_replay as replay

SOURCE='a'*40
AUDITOR='b'*40


def seal(body):
    body=dict(body)
    body.pop('qualification_sha256',None)
    return dict(body,qualification_sha256=replay.digest(body))


def qualification():
    return seal({'schema':'eonopt.release-qualification.v1','source_sha':SOURCE,
                 'core':{'source_sha':SOURCE,'workflow_run':'12',
                         'results':{k:'success' for k in replay.CORE}},
                 'periodic':{k:'c'*64 for k in ('task_sha256','state_sha256','view_sha256','sample_key')},
                 'multi_coupled':{'acceptance_sha256':'d'*64,'data_rank':2,'recovered':[.14,.26]},
                 'qualified_for_declared_synthetic_scope':True,'production_release_approved':False,
                 'outstanding':['frontend acceptance'],'scope':'synthetic fixture'})


class Replay(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)
        self.a=root/'original.json';self.b=root/'reviewed.json';self.out=root/'replay.json'
        self.value=qualification()
        self.write(self.a,self.value);self.write(self.b,self.value)

    def write(self,path,value):
        path.write_bytes(replay.canonical(value)+b'\n')

    def build(self):
        return replay.build(SOURCE,AUDITOR,'12','13',self.a,self.b)

    def test_agreement_distinguishes_auditor_from_tested_source(self):
        result=self.build()
        self.assertTrue(result['auditors_agree'])
        self.assertFalse(result['auditor_source_tested_by_these_runs'])
        self.assertFalse(result['production_release_approved'])
        self.assertEqual(result['tested_source_sha'],SOURCE)
        self.assertEqual(result['auditor_source_sha'],AUDITOR)
        self.assertEqual(result['replay_sha256'],replay.digest({k:v for k,v in result.items() if k!='replay_sha256'}))
        self.assertEqual(result,self.build())
        replay.publish(self.out,result)
        with self.assertRaises(FileExistsError):
            replay.publish(self.out,{})
        self.assertEqual(json.loads(self.out.read_bytes()),result)

    def test_valid_but_different_replay_fails_closed(self):
        changed=copy.deepcopy(self.value)
        changed['multi_coupled']['recovered'][0]=.141
        self.write(self.b,seal(changed))
        with self.assertRaisesRegex(ValueError,'auditors disagree'):
            self.build()

    def test_rehashed_source_run_scope_and_incomplete_gate_rejected(self):
        for mutate,message in (
            (lambda x:x.update(source_sha='e'*40),'tested source'),
            (lambda x:x['core'].update(workflow_run='99'),'core run'),
            (lambda x:x.update(production_release_approved=True),'qualification scope'),
            (lambda x:x['core']['results'].pop('core'),'core run'),
            (lambda x:x['multi_coupled'].update(data_rank=1),'coupled rank')):
            with self.subTest(message=message):
                changed=copy.deepcopy(self.value);mutate(changed)
                self.write(self.b,seal(changed))
                with self.assertRaisesRegex(ValueError,message):
                    self.build()

    def test_raw_digest_and_duplicate_members_rejected(self):
        self.write(self.b,dict(self.value,scope='forged'))
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            self.build()
        self.b.write_text('{"schema":1,"schema":2}',encoding='ascii')
        with self.assertRaisesRegex(ValueError,'duplicate'):
            self.build()

    def test_invalid_or_aliased_run_ids_rejected(self):
        for core,multi in [('0','13'),('12','12'),('12','abc')]:
            with self.assertRaises(ValueError):
                replay.build(SOURCE,AUDITOR,core,multi,self.a,self.b)


if __name__=='__main__':
    unittest.main()
