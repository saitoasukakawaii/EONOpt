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
import sensitivity_audit as sa
import sensitivity_delivery as delivery
import sensitivity_reference as ref

CLI = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
SPACE = b'x 0 1 linear\ny 0 1 linear\n'
MIXED = b'x 1 1000 log\ny -1 2 linear\n'
OUTPUTS = [{'name': 'a', 'unit': 'Pa'}, {'name': 'b', 'unit': 'mL'}]
SOBOL = [[0, 0], [1, 1], [1, 1], [0, 0], [1, 0], [0, 1], [0, 1], [1, 0]]


def shard(plan, rows):
    return {'schema': 'eonopt.response-shard.v1',
            'collection_sha256': plan['collection_sha256'], 'rows': rows}


def rehash(receipt):
    receipt['sensitivity_sha256'] = dr.digest(dr.canonical(receipt['sensitivity']))
    receipt.pop('delivery_sha256', None)
    receipt['delivery_sha256'] = dr.digest(dr.canonical(receipt))
    return receipt


class IndependentAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.fake = self.folder / 'binary'
        self.fake.write_bytes(b'fixture')

    def fixture(self, points=None):
        points = SOBOL if points is None else points
        with patch.object(dr, 'native', return_value=points):
            m = dr.create_manifest(self.fake, SPACE, 'sobol', 2, 7)
        p = collection.make_plan(m, OUTPUTS, 'a'*64)
        rows = [{'id': i, 'values': [x+2*y, 3*x-y]}
                for i, (x, y) in zip(m['row_ids'], points)]
        native = {'row_count': 8, 'response_count': 2, 'results': [
            {'first': [1/9, 7/9], 'total': [2/9, 8/9], 'variance': 2.25},
            {'first': [.5, -3.5], 'total': [4.5, .5], 'variance': 1.}]}
        with patch.object(dr, 'native', side_effect=[points, native]):
            receipt = delivery.finalize(self.fake, SPACE, m, p, [shard(p, rows)])
        return m, p, rows, receipt

    def test_analytic_and_no_native_call(self):
        m, p, rows, receipt = self.fixture()
        with patch.object(dr, 'native', side_effect=AssertionError('native call')):
            result = sa.audit(SPACE, m, p, [shard(p, rows)], receipt)
            alternate = sa.audit(SPACE, m, p, [shard(p, rows[4:]), shard(p, rows[:5])], receipt)
        self.assertEqual(result, alternate)
        self.assertTrue(result['passed'])
        self.assertEqual(result['outputs'][1]['reference']['first'], [.5, -3.5])
        self.assertEqual(result['outputs'][1]['reference']['total'], [4.5, .5])
        body = dict(result)
        key = body.pop('audit_sha256')
        self.assertEqual(key, dr.digest(dr.canonical(body)))

    def test_log_morris_effects_and_sample_deviation(self):
        q = [[0,0], [2/3,0], [2/3,2/3], [1,1], [1,1/3], [1/3,1/3]]
        points = [[1000.**x if x != 1 else 1000., -1+3*y] for x,y in q]
        table = [[2*x-3*y, x*y] for x,y in q]
        a,b = ref.reconstruct(MIXED, 'morris', 2, 4, ['x','y'], points, table)
        for x,y in zip(a['mean'], [2,-3]):
            self.assertAlmostEqual(x,y,places=12)
        for x,y in zip(b['mean'], [1/6,5/6]):
            self.assertAlmostEqual(x,y,places=12)
        for x in b['standard_deviation']:
            self.assertAlmostEqual(x, math.sqrt(2)/6, places=12)
        wrong = copy.deepcopy(points)
        wrong[1][1] = .2
        with self.assertRaisesRegex(ValueError, 'Morris'):
            ref.reconstruct(MIXED, 'morris', 2, 4, ['x','y'], wrong, table)

    def test_rehashed_forgery_and_invalid_geometry(self):
        m,p,rows,receipt = self.fixture()
        changed = copy.deepcopy(receipt)
        changed['sensitivity']['outputs'][0]['indices']['first'][0] = .8
        rehash(changed)
        with self.assertRaisesRegex(ValueError, 'independent sobol first'):
            sa.audit(SPACE,m,p,[shard(p,rows)],changed)
        wrong = copy.deepcopy(SOBOL)
        wrong[4][1] = .1
        m,p,rows,receipt = self.fixture(wrong)
        with self.assertRaisesRegex(ValueError, 'mixed block geometry'):
            sa.audit(SPACE,m,p,[shard(p,rows)],receipt)

    def test_binding_conflict_constant_and_atomic_failure(self):
        m,p,rows,receipt = self.fixture()
        with self.assertRaisesRegex(ValueError, 'space digest'):
            sa.audit(SPACE+b'#changed\n',m,p,[shard(p,rows)],receipt)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            sa.audit(SPACE,m,p,[shard(p,rows[:1])],receipt)
        conflict = copy.deepcopy(rows[0])
        conflict['values'][0] += 1
        with self.assertRaisesRegex(ValueError, 'conflicting retry'):
            sa.audit(SPACE,m,p,[shard(p,rows),shard(p,[conflict])],receipt)
        with self.assertRaisesRegex(ValueError, 'zero Sobol'):
            ref.reconstruct(SPACE,'sobol',2,None,['x','y'],SOBOL,[[1]]*8)
        with self.assertRaisesRegex(ValueError, 'variance underflow'):
            ref.reconstruct(SPACE,'sobol',2,None,['x','y'],SOBOL,[[x*1e-200] for x,y in SOBOL])
        space = self.folder/'space.txt'
        space.write_bytes(SPACE)
        files = [self.folder/x for x in ('manifest.json','plan.json','receipt.json','shard.json','out.json')]
        for path, value in zip(files,[m,p,receipt,shard(p,rows[:1]),{'previous': True}]):
            dr.atomic_json(path,value)
        old = files[-1].read_bytes()
        args = [sys.executable,str(Path(sa.__file__)),'--space',str(space)]
        for arg,path in zip(('manifest','plan','receipt','shard','output'),files):
            args += ['--'+arg,str(path)]
        proc = subprocess.run(args,capture_output=True,text=True)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn('incomplete',proc.stderr)
        self.assertEqual(files[-1].read_bytes(),old)

    @unittest.skipIf(CLI is None, 'native CLI not supplied')
    def test_actual_native_multiresponse(self):
        for method,count,levels in [('morris',8,6),('sobol',256,None)]:
            m = dr.create_manifest(CLI,MIXED,method,count,42,levels)
            p = collection.make_plan(m,OUTPUTS,'c'*64)
            rows = []
            for key,(x,y) in zip(m['row_ids'],m['points']):
                u = math.log(x)/math.log(1000.)
                v = (y+1)/3
                rows.append({'id':key,'values':[2*u-3*v,u*v]})
            parts = [shard(p,rows[1::2]),shard(p,rows[::2])]
            receipt = delivery.finalize(CLI,MIXED,m,p,parts)
            with patch.object(dr, 'native', side_effect=AssertionError('native call')):
                result = sa.audit(MIXED,m,p,reversed(parts),receipt)
            self.assertTrue(result['passed'])
            if method == 'morris':
                a = result['outputs'][0]['reference']
                for x,y in zip(a['mean'],[2,-3]):
                    self.assertAlmostEqual(x,y,places=12)


if __name__ == '__main__':
    unittest.main()
