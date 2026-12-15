import copy
import math
from pathlib import Path
import shutil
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
import sensitivity_uncertainty as uncertainty
import sensitivity_view as view
import sensitivity_workbench as workbench
import gui_view as gui

CLI = None
if __name__ == '__main__' and len(sys.argv) >= 3 and sys.argv[1] == '--native-cli':
    CLI = Path(sys.argv[2]).resolve(strict=True)
    del sys.argv[1:3]
OUTPUTS = [{'name': 'pressure', 'unit': 'Pa'}, {'name': 'volume', 'unit': 'mL'}]


def shard(plan, rows):
    return {'schema': 'eonopt.response-shard.v1', 'collection_sha256': plan['collection_sha256'], 'rows': rows}


def rehash(value, key):
    value.pop(key, None)
    value[key] = dr.digest(dr.canonical(value))


def fixture(binary, space, method, points, values, levels=None):
    d = len(points[0]); count = len(points) // (d + (2 if method == 'sobol' else 1))
    with patch.object(dr, 'native', return_value=points):
        m = dr.create_manifest(binary, space, method, count, 7, levels)
    p = collection.make_plan(m, OUTPUTS, 'a' * 64)
    rows = [{'id': key, 'values': row} for key, row in zip(m['row_ids'], values)]
    stats = reference.reconstruct(space, method, count, levels, m['parameters'], points, values)
    native = {'row_count': len(points), 'response_count': 2, 'results': stats}
    with patch.object(dr, 'native', side_effect=[points, native]):
        receipt = delivery.finalize(binary, space, m, p, [shard(p, rows)])
    return space, m, p, [shard(p, rows)], receipt


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name); self.binary = self.root / 'fixture-bin'; self.binary.write_bytes(b'fixture')
        points = [[0,0],[1,1],[1,1],[0,0],[1,0],[0,1],[0,1],[1,0]]
        self.args = fixture(self.binary, b'x 0 1 linear\ny 0 1 linear\n', 'sobol', points,
                            [[x+2*y,3*x-y] for x,y in points])

    def child(self, args, method, sample=None):
        space, manifest, plan, parts, receipt = args
        directory = self.root/method
        directory.mkdir()
        (directory/'space.txt').write_bytes(space)
        evidence = {'space':'space.txt', 'shards':['rows.json']}
        dr.atomic_json(directory/'rows.json', parts[0])
        for key, value in [('manifest',manifest), ('plan',plan), ('receipt',receipt), ('sampling',sample)]:
            if value is not None:
                evidence[key] = key+'.json'
                dr.atomic_json(directory/evidence[key], value)
        dr.atomic_json(directory/'request.json', dict(schema=gui.REQUEST, kind='sensitivity', evidence=evidence))
        return method+'/request.json'

    def test_workbench_paired_cli_and_forgery(self):
        points = [[0,0],[2/3,0],[2/3,2/3],[1,1],[1,1/3],[1/3,1/3]]
        morris = fixture(self.binary, self.args[0], 'morris', points,
                         [[x+2*y,3*x-y] for x,y in points], 4)
        sample = uncertainty.report(*self.args, replicates=100, seed=3)
        evidence = {'morris':self.child(morris,'morris'), 'sobol':self.child(self.args,'sobol',sample)}
        request, result = self.root/'request.json', self.root/'workbench.json'
        dr.atomic_json(request, dict(schema=gui.REQUEST, kind='sensitivity-workbench', evidence=evidence))
        def run(command):
            return subprocess.run([sys.executable,'-E','-s',gui.__file__,command,'--request',str(request),
                                   '--view',str(result)], capture_output=True)
        built = run('build')
        self.assertEqual(built.returncode, 0, built.stderr)
        self.assertEqual(run('verify').returncode, 0)
        envelope = collection.read_json(result)
        payload = envelope['payload']
        first, second = payload['outputs']
        self.assertEqual(first['comparison'][1]['ranks'], {'morris':1,'sobol':1})
        self.assertEqual(first['comparison'][0]['absolute_rank_gap'], 0)
        self.assertEqual(first['methods']['morris']['unit'], 'Pa')
        self.assertEqual(first['methods']['sobol']['unit'], '1')
        self.assertEqual(first['methods']['morris']['prefix_history'], [])
        self.assertEqual(first['methods']['sobol']['interval_status'], 'exploratory_small_sample')
        self.assertEqual(first['methods']['sobol']['ranking'][1]['interval'], [2/9,2/9])
        self.assertEqual(second['methods']['sobol']['ranking'][0]['reference'], 4.5)
        with self.assertRaisesRegex(ValueError, 'aliases evidence'):
            gui.build(request, self.root/'sobol'/'rows.json')
        first['comparison'][0]['ranks']['sobol'] = 99
        rehash(payload,'view_sha256')
        rehash(envelope,'envelope_sha256')
        dr.atomic_json(result,envelope)
        self.assertNotEqual(run('verify').returncode,0)
        sample['outputs'][0]['prefixes'][0]['count'] = 999
        rehash(sample,'sampling_sha256')
        dr.atomic_json(self.root/'sobol'/'sampling.json', sample)
        with self.assertRaisesRegex(ValueError,'recomputed evidence'):
            gui.build(request,result)

    def test_workbench_identity_and_recursion(self):
        request = self.root/'request.json'
        dr.atomic_json(request,dict(schema=gui.REQUEST,kind='sensitivity-workbench',
                                    evidence={'sobol':'request.json'}))
        with self.assertRaisesRegex(ValueError,'sensitivity child'):
            gui.build(request,self.root/'output.json')
        sobol = view.build(*self.args)
        with self.assertRaisesRegex(ValueError,'method mismatch'):
            workbench.build({'morris':sobol})
        points = [[0,0],[2/3,0],[2/3,2/3],[1,1],[1,1/3],[1/3,1/3]]
        morris = view.build(*fixture(self.binary,self.args[0],'morris',points,
                                     [[x+2*y,3*x-y] for x,y in points],4))
        for field in ('evaluation_sha256','space_sha256','response_unit'):
            other = copy.deepcopy(morris)
            if field == 'response_unit':
                other['outputs'][0][field] = 'kPa'
            else:
                other['source'][field] = '0'*64
            rehash(other,'view_sha256')
            with self.assertRaisesRegex(ValueError,'incompatible'):
                workbench.build({'sobol':sobol,'morris':other})

    def test_workbench_ties_and_prefix_gaps(self):
        self.assertEqual(workbench.ranks([1,2,2,-1]), [3,1,1,4])
        output = view.build(*self.args)['outputs'][0]
        output['prefixes'] = [{'count':i, 'estimate':{'total':v} if v else None,
                               'max_scaled_change':None}
                              for i,v in enumerate(([1,2],[2,1],None,[3,2]),2)]
        history = workbench.panel('sobol', output)['prefix_history']
        self.assertEqual([x['max_rank_shift'] for x in history], [None,1,None,None])
        self.assertIsNone(history[2]['ranks'])

    def test_no_sampling_preserves_nonclipped_indices_and_units(self):
        with patch.object(dr, 'native', side_effect=AssertionError('native call')):
            a = view.build(*self.args)
        self.assertEqual(a['schema'], view.SCHEMA)
        self.assertIsNone(a['sampling']); self.assertIsNone(a['source']['sampling_sha256'])
        self.assertEqual(a['outputs'][1]['interval_status'], 'not_requested')
        first, total, variance = a['outputs'][1]['series']
        self.assertEqual(first['values'][1]['reference'], -3.5)
        self.assertEqual(total['values'][0]['native'], 4.5)
        self.assertEqual(variance['unit'], '(mL)^2'); self.assertIsNone(variance['values'][0]['parameter'])
        self.assertIsNone(first['values'][0]['interval']); self.assertEqual(first['unit'], '1')
        body = dict(a); self.assertEqual(body.pop('view_sha256'), dr.digest(dr.canonical(body)))

    def test_sampling_replay_and_partition_invariance(self):
        sample = uncertainty.report(*self.args, replicates=100, seed=3)
        a = view.build(*self.args, sampling=sample)
        space, m, p, parts, receipt = self.args; rows = parts[0]['rows']
        b = view.build(space, m, p, iter([shard(p, rows[3:]), shard(p, rows[:4])]), receipt, sample)
        self.assertEqual(a, b)
        self.assertEqual(a['source']['sampling_sha256'], sample['sampling_sha256'])
        self.assertEqual(a['outputs'][0]['interval_status'], 'exploratory_small_sample')
        self.assertEqual(a['outputs'][0]['series'][1]['values'][0]['interval'], [2/9,2/9])
        self.assertEqual(a['outputs'][0]['prefixes'], sample['outputs'][0]['prefixes'])
        forged = copy.deepcopy(sample); forged['outputs'][0]['intervals']['first'][0] = [.2,.3]
        rehash(forged, 'sampling_sha256')
        with self.assertRaisesRegex(ValueError, 'recomputed evidence'):
            view.build(*self.args, sampling=forged)

    def test_degenerate_bootstrap_not_zero_filled(self):
        points = [[0],[1],[0],[1],[0],[1]]
        args = fixture(self.binary, b'x 0 1 linear\n', 'sobol', points, [[x,2*x] for x, in points])
        sample = uncertainty.report(*args, replicates=100, seed=9)
        a = view.build(*args, sampling=sample)
        for output in a['outputs']:
            self.assertEqual(output['interval_status'], 'unavailable_degenerate_resamples')
            self.assertGreater(output['invalid_replicates'],0)
            self.assertEqual(output['valid_replicates']+output['invalid_replicates'],100)
            for series in output['series']:
                self.assertTrue(all(x['interval'] is None for x in series['values']))

    def test_morris_normalized_effects_and_log_parameter(self):
        q = [[0,0],[2/3,0],[2/3,2/3],[1,1],[1,1/3],[1/3,1/3]]
        points = [[1000**u,-1+3*v] for u,v in q]
        args = fixture(self.binary, b'x 1 1000 log\ny -1 2 linear\n', 'morris', points,
                       [[2*u-3*v,u*v] for u,v in q], 4)
        a = view.build(*args, sampling=uncertainty.report(*args, replicates=100))
        self.assertEqual(a['parameters'][0]['scale'], 'log')
        self.assertEqual(a['index_coordinate_system'], 'normalized_parameter')
        mean, absolute, deviation = a['outputs'][0]['series']
        self.assertEqual(mean['unit'], 'Pa'); self.assertAlmostEqual(mean['values'][1]['reference'],-3.)
        self.assertAlmostEqual(absolute['values'][1]['reference'],3.)
        self.assertAlmostEqual(deviation['values'][1]['reference'],0.)

    def test_rehashed_delivery_and_missing_rows_rejected(self):
        space,m,p,parts,receipt = self.args
        bad = copy.deepcopy(receipt); bad['sensitivity']['outputs'][0]['indices']['first'][0] = .8
        bad['sensitivity_sha256'] = dr.digest(dr.canonical(bad['sensitivity'])); rehash(bad,'delivery_sha256')
        with self.assertRaisesRegex(ValueError,'independent sobol'):
            view.build(space,m,p,parts,bad)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            view.build(space,m,p,[shard(p,parts[0]['rows'][:1])],receipt)

    def test_relocated_cli_and_forged_view(self):
        space,m,p,parts,receipt = self.args
        tools = self.root/'relocated tools'; tools.mkdir()
        for name in ('sensitivity_view','sensitivity_uncertainty','sensitivity_sampling','sensitivity_reference',
                     'sensitivity_audit','sensitivity_delivery','collect_design_responses','design_receipts'):
            shutil.copyfile(Path(view.__file__).with_name(name+'.py'), tools/(name+'.py'))
        sp = self.root/'space.txt'; sp.write_bytes(space)
        paths = [self.root/(name+'.json') for name in ('manifest','plan','shard','receipt','view','sampling')]
        for path,value in zip(paths,[m,p,parts[0],receipt,{},uncertainty.report(*self.args,replicates=100)]):
            dr.atomic_json(path,value)
        def run(command, dest=paths[4]):
            args = [sys.executable,'-E','-s',str(tools/'sensitivity_view.py'),command,'--space',str(sp),'--view',str(dest)]
            for name,path in zip(('manifest','plan','shard','receipt','sampling'),[*paths[:4],paths[5]]):
                args.extend(('--'+name,str(path)))
            return subprocess.run(args,cwd=self.root,capture_output=True,text=True)
        r = run('build'); self.assertEqual(r.returncode,0,r.stderr)
        original = paths[4].read_bytes(); self.assertEqual(run('verify').returncode,0)
        bad = collection.read_json(paths[4]); bad['outputs'][0]['series'][0]['values'][0]['reference']=.99
        rehash(bad,'view_sha256'); dr.atomic_json(paths[4],bad)
        self.assertNotEqual(run('verify').returncode,0)
        self.assertEqual(run('build').returncode,0); self.assertEqual(paths[4].read_bytes(),original)
        self.assertNotEqual(run('build',paths[2]).returncode,0)
        dr.atomic_json(paths[2],shard(p,parts[0]['rows'][:1])); self.assertNotEqual(run('build').returncode,0)
        self.assertEqual(paths[4].read_bytes(),original)

    @unittest.skipIf(CLI is None,'native CLI not supplied')
    def test_native_mixed_design_delivery(self):
        space=b'x 1 1000 log\ny -1 2 linear\n'
        for method,count,levels in [('morris',24,6),('sobol',32,None)]:
            m=dr.create_manifest(CLI,space,method,count,42,levels);p=collection.make_plan(m,OUTPUTS,'b'*64)
            rows=[]
            for key,(x,y) in zip(m['row_ids'],m['points']):
                u,v=math.log(x)/math.log(1000.),(y+1)/3
                rows.append({'id':key,'values':[2*u-3*v,u*v]})
            parts=[shard(p,rows[::2]),shard(p,rows[1::2])];r=delivery.finalize(CLI,space,m,p,parts)
            s=uncertainty.report(space,m,p,parts,r,replicates=100,seed=9)
            with patch.object(dr,'native',side_effect=AssertionError('native call')):
                a=view.build(space,m,p,iter(parts),r,s)
            panel = workbench.build({method:a})['outputs'][0]
            self.assertIsNone(panel['comparison'][0]['absolute_rank_gap'])
            history = panel['methods'][method]['prefix_history']
            self.assertEqual(history[-1]['count'], count)
            self.assertEqual(history[-1]['ranks'], [2,1])
            self.assertEqual(a['design']['base_count'],count)
            self.assertEqual(a['outputs'][0]['interval_status'],'estimated')
            if method=='morris': self.assertAlmostEqual(a['outputs'][0]['series'][0]['values'][1]['reference'],-3.)


if __name__ == '__main__': unittest.main()
