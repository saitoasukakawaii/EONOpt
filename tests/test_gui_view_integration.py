"""Exercise the facade against real audited providers, not synthetic envelope callbacks."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import gui_view as gui
import gui_workflow as workflow


def write(path, value):
    path.write_bytes(gui.canonical(value))


class ProviderIntegration(unittest.TestCase):
    def test_inverse_task(self):
        import inverse_task as task
        import inverse_task_view as direct
        from test_inverse_task_integration import TaskIntegration
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            problem, _ = TaskIntegration().fixture(root)
            job = root/'job'
            task.prepare(problem, job)
            task.run(job)
            request, output = root/'request.json', root/'view.json'
            write(request, {'schema':gui.REQUEST, 'kind':'inverse-task', 'evidence':{'root':'job'}})
            before = (job/'state.json').read_bytes()
            with patch.object(task, 'execute', side_effect=AssertionError('unexpected model dispatch')):
                expected = direct.build(job)
                result = gui.build(request, output)
                self.assertEqual(result['payload'], expected)
                gui.publish(output, result)
                self.assertEqual(gui.verify(request, output), result)
                self.assertTrue(result['payload']['completion']['stationary'])
                self.assertEqual((job/'state.json').read_bytes(), before)
                # Aggregate the actual inverse evidence with independent
                # sensitivity and pinned joint-periodic fixture views.
                import design_receipts as dr
                import sensitivity_uncertainty as uncertainty
                from test_sensitivity_view import fixture
                binary=root/'fixture-bin'
                binary.write_bytes(b'fixture')
                points=[[0,0],[1,1],[1,1],[0,0],[1,0],[0,1],[0,1],[1,0]]
                space,manifest,plan,shards,receipt=fixture(binary,b'x 0 1 linear\ny 0 1 linear\n',
                    'sobol',points,[[x+2*y,3*x-y] for x,y in points])
                sampling=uncertainty.report(space,manifest,plan,shards,receipt,replicates=100,seed=3)
                (root/'space.txt').write_bytes(space)
                for name,value in (('manifest',manifest),('plan',plan),('receipt',receipt),
                                   ('shard',shards[0]),('sampling',sampling)):
                    write(root/(name+'.json'),value)
                sensitivity_request=root/'sensitivity-request.json'
                write(sensitivity_request,{'schema':gui.REQUEST,'kind':'sensitivity','evidence':{
                    'space':'space.txt','manifest':'manifest.json','plan':'plan.json','receipt':'receipt.json',
                    'shards':['shard.json'],'sampling':'sampling.json'}})
                entries=[('inverse-task',request),('sensitivity',sensitivity_request)]
                if (ROOT/'integrations/cardio_periodic/joint_periodic_view.py').is_file():
                    sys.path.insert(0,str(ROOT/'integrations/cardio_periodic'))
                    self.addCleanup(sys.path.pop,0)
                    from test_audit_joint_periodic import encode, fixture as joint_fixture
                    summary,rows=map(encode,joint_fixture())
                    (root/'summary.csv').write_bytes(summary)
                    (root/'rows.csv').write_bytes(rows)
                    joint_request=root/'joint-request.json'
                    write(joint_request,{'schema':gui.REQUEST,'kind':'joint-periodic',
                                         'evidence':{'summary':'summary.csv','rows':'rows.csv'}})
                    entries.append(('joint-periodic',joint_request))
                with patch.object(dr,'native',side_effect=AssertionError('unexpected native dispatch')):
                    bundle_request,bundle=root/'workflow-request.json',root/'workflow.json'
                    manifest_entries=[]
                    for kind,path in entries:
                        e=gui.build(path,bundle)
                        manifest_entries.append({'model_id':'synthetic','case_id':kind,'kind':kind,
                            'request':path.name,'expected_envelope_sha256':e['envelope_sha256']})
                    write(bundle_request,{'schema':workflow.REQUEST,'entries':manifest_entries})
                    built=workflow.build(bundle_request,bundle)
                    gui.publish(bundle,built)
                    self.assertEqual(workflow.verify(bundle_request,bundle),built)
                    self.assertEqual([e['kind'] for e in built['entries']],[k for k,_ in entries])
                report = task.read(job/'run/inverse_report.json')
                path = job/'run/evaluations'/report['evaluation_receipts'][0]['key']
                receipt = task.read(path/'success.json')
                (path/receipt['attempt']/'responses.json').write_text('{"responses":[99]}', encoding='ascii')
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    gui.verify(request, output)

    def test_inverse_workbench_rank_deficiency(self):
        import inverse_task as task
        import inverse_workbench as workbench
        from test_inverse_task_integration import TaskIntegration
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            problem, model = TaskIntegration().fixture(root)
            model.write_text("import json,sys\np=json.load(open('parameters.json'))\n"
                             "json.dump({'responses':[(p['x']+p['y'])*float(sys.argv[1])]},"
                             "open('responses.json','w'))\n", encoding='utf-8')
            config = task.read(problem)
            config['parameters'].append(dict(config['parameters'][0], name='y'))
            for entry in config['experiments']:
                spec = root/entry['spec']
                write(spec, dict(task.read(spec), parameters=['x', 'y']))
            write(problem, config)
            job = root/'job'
            task.prepare(problem, job)
            task.run(job)
            req, dest = root/'diagnostics.json', root/'result.json'
            write(req, dict(schema=gui.REQUEST, kind='inverse-workbench', evidence={'root':'job'}))
            with patch.object(task, 'execute', side_effect=AssertionError('model replay')):
                result = gui.build(req, dest)
                gui.publish(dest, result)
                self.assertEqual(gui.verify(req, dest), result)
            data = result['payload']
            self.assertIn('data_rank_deficient', data['warnings'])
            self.assertIn('gaussian_range_exceeds_bounds', data['warnings'])
            self.assertEqual(data['identifiability']['nullity'], 1)
            self.assertEqual(data['identifiability']['data_rank'], 1)
            self.assertEqual(len(data['identifiability']['scaled_qr_pivots']), 1)
            self.assertLess(data['correlation_pairs'][0]['correlation'], -.99)
            for p in data['parameters']:
                self.assertAlmostEqual(p['scaled_data_column_norm'], 30., places=6)
                self.assertTrue(p['extends_past_bounds'])
                self.assertLess(p['local_gaussian_95'][0], p['lower'])
            self.assertAlmostEqual(data['residuals']['train']['initial']['weighted_rmse'], 12.)
            self.assertAlmostEqual(data['residuals']['holdout']['initial']['weighted_rmse'], 18.)
            history = data['history']
            self.assertAlmostEqual(history['initial']['objective'], 72.)
            self.assertGreater(history['accepted'][-1]['prior_objective'], 0.)
            report = task.read(job/'run/inverse_report.json')
            self.assertAlmostEqual(history['accepted'][-1]['objective'], report['calibration']['objective'])
            report['calibration']['trace'][0]['objective'] += 1
            with self.assertRaisesRegex(ValueError, 'accepted objective'):
                workbench.history(report, data['parameters'], data['experiments']['train'])
            history['accepted'][0]['objective'] += 1
            data.pop('view_sha256')
            data['view_sha256'] = gui.digest(data)
            result.pop('envelope_sha256')
            result['envelope_sha256'] = gui.digest(result)
            write(dest, result)
            with self.assertRaisesRegex(ValueError, 'recomputed evidence'):
                gui.verify(req, dest)

    def test_sensitivity(self):
        import design_receipts as dr
        import sensitivity_view as direct
        import sensitivity_uncertainty as uncertainty
        from test_sensitivity_view import fixture
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            binary = root/'fixture-bin'
            binary.write_bytes(b'fixture')
            points = [[0,0],[1,1],[1,1],[0,0],[1,0],[0,1],[0,1],[1,0]]
            space, manifest, plan, shards, receipt = fixture(binary, b'x 0 1 linear\ny 0 1 linear\n',
                'sobol', points, [[x+2*y,3*x-y] for x,y in points])
            sampling = uncertainty.report(space, manifest, plan, shards, receipt, replicates=100, seed=3)
            (root/'space.txt').write_bytes(space)
            for name,value in (('manifest',manifest),('plan',plan),('receipt',receipt),
                               ('shard',shards[0]),('sampling',sampling)):
                write(root/(name+'.json'),value)
            request, output = root/'request.json',root/'view.json'
            write(request, {'schema':gui.REQUEST,'kind':'sensitivity','evidence':{
                'space':'space.txt','manifest':'manifest.json','plan':'plan.json','receipt':'receipt.json',
                'shards':['shard.json'],'sampling':'sampling.json'}})
            with patch.object(dr, 'native', side_effect=AssertionError('unexpected native dispatch')):
                expected = direct.build(space,manifest,plan,shards,receipt,sampling)
                result = gui.build(request,output)
                self.assertEqual(result['payload'],expected)
                gui.publish(output,result)
                self.assertEqual(gui.verify(request,output),result)
                self.assertEqual(result['payload']['outputs'][1]['series'][0]['values'][1]['reference'],-3.5)
                write(root/'shard.json',dict(shards[0],rows=shards[0]['rows'][:1]))
                with self.assertRaisesRegex(ValueError,'incomplete'):
                    gui.verify(request,output)

    @unittest.skipUnless((ROOT/'integrations/cardio_periodic/test_audit_joint_periodic.py').is_file()
                        and (ROOT/'integrations/cardio_periodic/joint_periodic_view.py').is_file(),
                        'joint-periodic provider not present on this branch')
    def test_joint_periodic(self):
        sys.path.insert(0,str(ROOT/'integrations/cardio_periodic'))
        self.addCleanup(sys.path.pop,0)
        import joint_periodic_view as direct
        from test_audit_joint_periodic import encode, fixture
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            summary, rows = map(encode,fixture())
            (root/'summary.csv').write_bytes(summary)
            (root/'rows.csv').write_bytes(rows)
            request,output = root/'request.json',root/'view.json'
            write(request,{'schema':gui.REQUEST,'kind':'joint-periodic',
                           'evidence':{'summary':'summary.csv','rows':'rows.csv'}})
            result=gui.build(request,output)
            self.assertEqual(result['payload'],direct.build(summary,rows))
            gui.publish(output,result)
            self.assertEqual(gui.verify(request,output),result)
            self.assertFalse(result['payload']['prospective']['acquired'])


if __name__ == '__main__':
    unittest.main()
