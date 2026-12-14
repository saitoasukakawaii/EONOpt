import copy
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import collect_design_responses as collection
import design_receipts as dr
import sensitivity_delivery as delivery
import sensitivity_reference as reference
import sensitivity_fidelity_report as fr

CLI = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
SPACE = b'x 0 1 linear\ny 0 1 linear\n'
OUTPUTS = [{'name':'p','unit':'Pa'}, {'name':'v','unit':'mL'}]


def blocks(a,b):
    return a+b+[[y[0],x[1]] for x,y in zip(a,b)]+[[x[0],y[1]] for x,y in zip(a,b)]


def fake_delivery(cli, points, count, identity, shift=0., outputs=None):
    outputs = OUTPUTS if outputs is None else outputs
    with patch.object(dr,'native',return_value=points):
        manifest = dr.create_manifest(cli,SPACE,'sobol',count,42)
    plan = collection.make_plan(manifest,outputs,identity*64)
    table = [[x+2*y+shift,3*x-y+shift] for x,y in points]
    rows = [{'id':key,'values':v} for key,v in zip(manifest['row_ids'],table)]
    shard = {'schema':'eonopt.response-shard.v1','collection_sha256':plan['collection_sha256'],'rows':rows}
    expected = reference.reconstruct(SPACE,'sobol',count,None,manifest['parameters'],points,table)
    native = {'row_count':len(points),'response_count':len(outputs),'results':expected}
    with patch.object(dr,'native',side_effect=[points,native]):
        receipt = delivery.finalize(cli,SPACE,manifest,plan,[shard])
    return manifest,plan,[shard],receipt


class FidelityReport(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder=Path(temp.name)
        self.fake=self.folder/'cli'
        self.fake.write_bytes(b'test')
        a,b=[[0,0],[1,1],[.25,.75],[.5,.5]],[[1,1],[0,0],[.75,.25],[.25,.75]]
        self.low_points,self.high_points=blocks(a,b),blocks(a[:2],b[:2])
        self.low=fake_delivery(self.fake,self.low_points,4,'a')
        self.high=fake_delivery(self.fake,self.high_points,2,'b',7.)

    def report(self,low=None,high=None):
        with patch.object(dr,'native',side_effect=AssertionError('no native invocation')):
            return fr.report(SPACE,*(self.low if low is None else low),
                             *(self.high if high is None else high),
                             max_new_rows=8,cost_per_high_row=3,cost_budget=12)

    def test_bound_receipt(self):
        r=self.report()
        self.assertEqual(r['low_count'],4)
        self.assertEqual(r['high_count'],2)
        self.assertEqual(r['paired_rows'],8)
        self.assertEqual(r['allocation']['affordable_high_count'],3)
        self.assertEqual(r['low']['evaluation_sha256'],'a'*64)
        self.assertEqual(r['high']['evaluation_sha256'],'b'*64)
        for v in r['outputs']:
            self.assertEqual(v['low_full'],v['high_corrected'])
            self.assertEqual(v['paired_response_bias'],7.)
        body=dict(r)
        self.assertEqual(body.pop('multifidelity_sha256'),fr.digest(body))
        lm,lp,shards,lr=self.low
        rows=shards[0]['rows']
        parts=[dict(shards[0],rows=rows[4:]),dict(shards[0],rows=rows[:5])]
        self.assertEqual(r,self.report(low=(lm,lp,parts,lr)))

    def test_reject_bad_pairing_identity_and_units(self):
        points=blocks([[.1,0],[1,1]],[[1,1],[0,0]])
        bad=fake_delivery(self.fake,points,2,'b',7.)
        with self.assertRaisesRegex(ValueError,'nested'):
            self.report(high=bad)
        same=fake_delivery(self.fake,self.high_points,2,'a',7.)
        with self.assertRaisesRegex(ValueError,'distinct'):
            self.report(high=same)
        units=copy.deepcopy(OUTPUTS)
        units[0]['unit']='mmHg'
        bad=fake_delivery(self.fake,self.high_points,2,'b',7.,units)
        with self.assertRaisesRegex(ValueError,'units'):
            self.report(high=bad)

    def test_reject_forged_and_partial(self):
        hm,hp,hs,hr=self.high
        wrong=copy.deepcopy(hr)
        wrong['sensitivity']['outputs'][0]['indices']['first'][0]=.8
        wrong['sensitivity_sha256']=fr.digest(wrong['sensitivity'])
        wrong.pop('delivery_sha256')
        wrong['delivery_sha256']=fr.digest(wrong)
        with self.assertRaisesRegex(ValueError,'independent sobol'):
            self.report(high=(hm,hp,hs,wrong))
        with self.assertRaisesRegex(ValueError,'incomplete'):
            self.report(high=(hm,hp,[dict(hs[0],rows=hs[0]['rows'][:1])],hr))

    def test_cli_preserves_output(self):
        space=self.folder/'space.txt'
        space.write_bytes(SPACE)
        output=self.folder/'report.json'
        dr.atomic_json(output,{'previous':True})
        args=[sys.executable,str(Path(fr.__file__)),'--space',str(space),'--output',str(output),
              '--max-new-rows','8','--cost-per-high-row','3','--cost-budget','12']
        for f,(m,p,s,r) in [('low',self.low),('high',self.high)]:
            for kind,value in [('manifest',m),('plan',p),('shard',s[0]),('receipt',r)]:
                path=self.folder/(f+'-'+kind+'.json')
                dr.atomic_json(path,value)
                args.extend(('--'+f+'-'+kind,str(path)))
        proc=subprocess.run(args,capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertEqual(collection.read_json(output),self.report())
        original=output.read_bytes()
        dr.atomic_json(self.folder/'high-shard.json',dict(self.high[2][0],rows=self.high[2][0]['rows'][:1]))
        proc=subprocess.run(args,capture_output=True,text=True)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn('incomplete',proc.stderr)
        self.assertEqual(output.read_bytes(),original)

    @unittest.skipIf(CLI is None,'native CLI not supplied')
    def test_native_nested_two_fidelities(self):
        def make(n,identity,shift):
            m=dr.create_manifest(CLI,SPACE,'sobol',n,42)
            p=collection.make_plan(m,OUTPUTS,identity*64)
            rows=[{'id':key,'values':[x+2*y+shift,3*x-y+shift]}
                  for key,(x,y) in zip(m['row_ids'],m['points'])]
            s=[{'schema':'eonopt.response-shard.v1','collection_sha256':p['collection_sha256'],'rows':rows}]
            return m,p,s,delivery.finalize(CLI,SPACE,m,p,s)
        r=self.report(low=make(64,'c',0.),high=make(32,'d',7.))
        self.assertEqual(r['paired_rows'],128)
        for v in r['outputs']:
            self.assertAlmostEqual(v['paired_response_bias'],7.,places=12)
            self.assertIsNotNone(v['high_corrected']['estimate'])
            for key in ('first','total'):
                for a,b in zip(v['low_full']['estimate'][key],v['high_corrected']['estimate'][key]):
                    self.assertAlmostEqual(a,b,places=12)


if __name__=='__main__': unittest.main()
