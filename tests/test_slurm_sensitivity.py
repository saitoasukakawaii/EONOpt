import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import collect_design_responses as c
import design_receipts as dr
import local_sensitivity as local
import sensitivity_batches as batches
import slurm_campaign as campaign
import slurm_sensitivity as slurm

SPACE = b'x 0 1 linear\ny 0 1 linear\n'
OUTPUTS = [{'name': 'pressure', 'unit': 'Pa'}, {'name': 'flow', 'unit': 'm3/s'}]
WORKER = """import json
from pathlib import Path
p = json.loads(Path('parameters.json').read_text())
x, y = p['x'], p['y']
Path('responses.json').write_text(json.dumps({'responses': [x-2*y, -3*x+4*y]}))
"""


class SlurmSensitivityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.root = self.path / 'campaign'
        self.folder = self.path / 'shards'
        self.folder.mkdir()
        model = self.path / 'worker.py'
        model.write_text(WORKER, encoding='utf-8')
        binary = self.path / 'fixture'
        binary.write_bytes(b'fixture')
        points = [[0, 0], [0, 0], [.25, 0], [.5, .1], [.75, .1], [1, .2]]
        with patch.object(dr, 'native', return_value=points):
            self.m = dr.create_manifest(binary, SPACE, 'morris', 2, 7, 4)
        self.spec = {'parameters': ['x', 'y'], 'responses': ['pressure', 'flow'],
                     'command': [sys.executable, 'worker.py'],
                     'inputs': {'worker.py': str(model)}, 'deterministic': True,
                     'inherit_env': ['PATH', 'SYSTEMROOT', 'LD_LIBRARY_PATH',
                                     'DYLD_LIBRARY_PATH', 'EONOPT_TEST_RUNTIME_MARKER'],
                     'identity': {'solver_revision': 'fixture', 'configuration_id': 'linear',
                                  'data_id': 'manufactured', 'environment_id': 'test', 'seed': 7}}
        self.env = patch.dict(os.environ, {'EONOPT_TEST_RUNTIME_MARKER': 'frozen'})
        self.env.start()
        self.addCleanup(self.env.stop)
        digest, _, _ = local.evaluation_identity(self.spec, self.m)
        self.p = c.make_plan(self.m, OUTPUTS, digest)

    def shards(self):
        return c.read_shards(batches.shard_paths([], self.folder))

    def initialize(self):
        return slurm.initialize(self.root, self.m, self.p, self.spec, self.shards(),
                                6, 0, 2, 1, '01:00:00')

    def harvest(self):
        return slurm.harvest(self.root, self.m, self.p, self.folder)

    def test_pending_mapping_actual_workers_and_selective_retry(self):
        row = {'id': self.m['row_ids'][-1], 'values': [1-2*.2, -3+4*.2]}
        batches.publish_shard(self.folder / 'existing.json',
                              {'schema': 'eonopt.response-shard.v1',
                               'collection_sha256': self.p['collection_sha256'], 'rows': [row]})
        init = self.initialize()
        self.assertEqual((init['pending_rows'], init['tasks']), (5, 4))
        calls = []

        def submit(args, **kwargs):
            calls.append(args)
            return str(123 + len(calls) - 1)

        def query(args, **kwargs):
            if args[args.index('-j') + 1] == '123':
                return '123_0|COMPLETED|0:0\n123_1|FAILED|1:0\n123_2|TIMEOUT|1:0\n123_3|RUNNING|0:0\n'
            return '124_1|COMPLETED|0:0\n'

        self.assertEqual(slurm.dispatch(self.root, self.m, self.p, query=query,
                                        execute=submit)['indices'], [0, 1, 2, 3])
        campaign.worker(self.root, 0)
        a = self.harvest()
        self.assertEqual((a['verified_tasks'], a['verified_rows'], a['new_rows']), (1, 2, 2))
        self.assertEqual(self.harvest()['new_rows'], 0)
        status = slurm.scheduler_status(self.root, self.m, self.p, query=query)
        self.assertEqual([t['state'] for t in status['tasks']],
                         ['VERIFIED', 'FAILED', 'TIMEOUT', 'RUNNING'])
        self.assertEqual(status['tasks'][0]['row_ids'], self.m['row_ids'][:2])
        self.assertEqual(slurm.dispatch(self.root, self.m, self.p, ['FAILED'],
                                        query=query, execute=submit)['indices'], [1])
        self.assertIn('--array=1%2', calls[-1])
        campaign.worker(self.root, 1)
        self.assertFalse(slurm.dispatch(self.root, self.m, self.p, ['FAILED'],
                                         query=query, execute=submit)['submitted'])
        with self.assertRaisesRegex(ValueError, 'terminal'):
            slurm.dispatch(self.root, self.m, self.p, ['RUNNING'], query=query, execute=submit)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.harvest()['new_rows'], 1)
        campaign.worker(self.root, 2)
        campaign.worker(self.root, 3)
        self.assertTrue(self.harvest()['complete'])
        state, table = c.collect(self.m, self.p, self.shards())
        self.assertTrue(state['complete'])
        self.assertEqual([r['values'] for r in table['rows']],
                         [[x-2*y, -3*x+4*y] for x, y in self.m['points']])
        self.assertEqual(len(list((self.root / 'runs').glob('*/attempt-*'))), 4)

    def test_runtime_identity_and_tampered_receipt(self):
        self.initialize()
        with patch.dict(os.environ, {'EONOPT_TEST_RUNTIME_MARKER': 'changed'}):
            with self.assertRaisesRegex(RuntimeError, 'runtime differs'):
                campaign.worker(self.root, 0)
        self.assertFalse((self.root / 'runs').exists())
        worker = campaign.worker(self.root, 0)
        self.assertEqual(self.harvest()['new_rows'], 2)
        raw = self.root / 'runs' / worker['receipt']['key'] / worker['receipt']['attempt'] / 'responses.json'
        raw.write_text('{"responses":[999,999]}')
        with self.assertRaisesRegex(RuntimeError, 'invalid campaign success receipt'):
            self.harvest()
        self.assertEqual(c.collect(self.m, self.p, self.shards())[0]['received'], 2)

    def test_binding_and_uncertain_submission(self):
        self.initialize()
        path = self.root / 'binding.json'
        original = c.read_json(path)
        bad = copy.deepcopy(original)
        bad['groups'][0]['row_ids'].reverse()
        dr.atomic_json(path, bad)
        with self.assertRaisesRegex(ValueError, 'binding mismatch'):
            slurm.load_binding(self.root, self.m, self.p)
        dr.atomic_json(path, original)

        def lost(*args, **kwargs):
            raise RuntimeError('lost reply')

        with self.assertRaisesRegex(RuntimeError, 'lost reply'):
            slurm.dispatch(self.root, self.m, self.p, query=lambda *a, **k: '', execute=lost)
        self.assertTrue(slurm.scheduler_status(self.root, self.m, self.p,
                                                query=lambda *a, **k: '')['uncertain_submission'])
        with self.assertRaisesRegex(RuntimeError, 'outcome uncertain'):
            slurm.dispatch(self.root, self.m, self.p, ['FAILED'],
                           query=lambda *a, **k: '', execute=lambda *a, **k: self.fail('resubmitted'))


if __name__ == '__main__':
    unittest.main()
