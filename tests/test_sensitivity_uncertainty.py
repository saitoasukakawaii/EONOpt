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
import sensitivity_uncertainty as su

CLI = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
SPACE = b'x 0 1 linear\ny 0 1 linear\n'
POINTS = [[0,0],[1,1],[1,1],[0,0],[1,0],[0,1],[0,1],[1,0]]
OUTPUTS = [{'name':'a','unit':'Pa'}, {'name':'b','unit':'mL'}]


def shard(p, rows):
    return {'schema':'eonopt.response-shard.v1',
            'collection_sha256':p['collection_sha256'], 'rows':rows}


def rehash(r):
    r['sensitivity_sha256'] = dr.digest(dr.canonical(r['sensitivity']))
    r.pop('delivery_sha256', None)
    r['delivery_sha256'] = dr.digest(dr.canonical(r))


class Integration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        fake = self.folder / 'binary'
        fake.write_bytes(b'fixture')
        with patch.object(dr,'native',return_value=POINTS):
            self.m = dr.create_manifest(fake,SPACE,'sobol',2,7)
        self.p = collection.make_plan(self.m,OUTPUTS,'a'*64)
        self.rows = [{'id':key,'values':[x+2*y,3*x-y]}
                     for key,(x,y) in zip(self.m['row_ids'],POINTS)]
        native = {'row_count':8,'response_count':2,'results':[
            {'first':[1/9,7/9],'total':[2/9,8/9],'variance':2.25},
            {'first':[.5,-3.5],'total':[4.5,.5],'variance':1.}]}
        with patch.object(dr,'native',side_effect=[POINTS,native]):
            self.r = delivery.finalize(fake,SPACE,self.m,self.p,[shard(self.p,self.rows)])

    def test_binding_and_determinism(self):
        with patch.object(dr,'native',side_effect=AssertionError('native call')):
            a = su.report(SPACE,self.m,self.p,[shard(self.p,self.rows)],self.r,replicates=100)
            b = su.report(SPACE,self.m,self.p,[shard(self.p,self.rows[3:]),
                          shard(self.p,self.rows[:4])],self.r,replicates=100)
        self.assertEqual(a,b)
        self.assertEqual(a['delivery_sha256'],self.r['delivery_sha256'])
        self.assertEqual(a['evaluation_sha256'],self.p['evaluation_sha256'])
        self.assertEqual([x['name'] for x in a['outputs']],['a','b'])
        self.assertEqual(a['outputs'][0]['intervals']['total'],[[2/9,2/9],[8/9,8/9]])
        body = dict(a)
        self.assertEqual(body.pop('sampling_sha256'), dr.digest(dr.canonical(body)))

    def test_rehashed_wrong_result_and_partial(self):
        bad = copy.deepcopy(self.r)
        bad['sensitivity']['outputs'][0]['indices']['first'][0] = .8
        rehash(bad)
        with self.assertRaisesRegex(ValueError,'independent sobol'):
            su.report(SPACE,self.m,self.p,[shard(self.p,self.rows)],bad,replicates=100)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            su.report(SPACE,self.m,self.p,[shard(self.p,self.rows[:1])],self.r,replicates=100)

    def test_cli_atomic_success_and_failure(self):
        space = self.folder/'space.txt'
        space.write_bytes(SPACE)
        files = [self.folder/x for x in ('manifest.json','plan.json','receipt.json','shard.json','out.json')]
        for path,value in zip(files,[self.m,self.p,self.r,shard(self.p,self.rows),{'old':True}]):
            dr.atomic_json(path,value)
        args = [sys.executable,str(Path(su.__file__)),'--space',str(space),'--replicates','100']
        for flag,path in zip(('manifest','plan','receipt','shard','output'),files):
            args += ['--'+flag,str(path)]
        proc = subprocess.run(args,capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        old = files[-1].read_bytes()
        self.assertEqual(collection.read_json(files[-1])['schema'],'eonopt.sensitivity-sampling.v1')
        dr.atomic_json(files[3],shard(self.p,self.rows[:1]))
        proc = subprocess.run(args,capture_output=True,text=True)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn('incomplete',proc.stderr)
        self.assertEqual(files[-1].read_bytes(),old)

    @unittest.skipIf(CLI is None,'native CLI not supplied')
    def test_native_mixed_multiresponse(self):
        space = b'x 1 1000 log\ny -1 2 linear\n'
        for method,n,levels in [('morris',24,6),('sobol',128,None)]:
            m = dr.create_manifest(CLI,space,method,n,42,levels)
            p = collection.make_plan(m,OUTPUTS,'b'*64)
            rows = []
            for key,(x,y) in zip(m['row_ids'],m['points']):
                u,v = math.log(x)/math.log(1000.),(y+1)/3
                rows.append({'id':key,'values':[2*u-3*v,u*v]})
            parts = [shard(p,rows[1::2]),shard(p,rows[::2])]
            receipt = delivery.finalize(CLI,space,m,p,parts)
            with patch.object(dr,'native',side_effect=AssertionError('native call')):
                a = su.report(space,m,p,reversed(parts),receipt,replicates=100,seed=9)
            self.assertEqual(a['base_count'],n)
            self.assertEqual(a['prefix_counts'][-1],n)
            self.assertEqual(a['outputs'][0]['valid_replicates'],100)
            self.assertEqual(a['outputs'][0]['invalid_replicates'],0)
            self.assertEqual(a['outputs'][0]['interval_status'],'estimated')
            if method == 'morris':
                for bounds,truth in zip(a['outputs'][0]['intervals']['mean'],[2,-3]):
                    for value in bounds:
                        self.assertAlmostEqual(value,truth,places=12)


if __name__ == '__main__':
    unittest.main()
