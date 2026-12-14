import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import collect_design_responses as c
import design_receipts as dr
import local_sensitivity as local
import sensitivity_batches as batches

SPACE = b'x 0 1 linear\ny 0 1 linear\n'
OUTPUTS = [{'name': 'pressure', 'unit': 'Pa'}, {'name': 'flow', 'unit': 'm3/s'}]
WORKER = """import json
from pathlib import Path
import sys

p = json.loads(Path('parameters.json').read_text())
x, y = p['x'], p['y']
marker = Path(sys.argv[1])
# Manufactured transient failure: it changes availability, never valid values.
if x == .25 and not marker.exists():
    marker.touch()
    sys.exit(7)
Path('responses.json').write_text(json.dumps({'responses': [x-2*y, -3*x+4*y]}))
"""


class LocalExecutionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.root = self.path / 'cache'
        self.shards = self.path / 'shards'
        self.shards.mkdir()
        self.worker = self.path / 'worker.py'
        self.worker.write_text(WORKER, encoding='utf-8')
        binary = self.path / 'fixture'
        binary.write_bytes(b'fixture')
        points = [[0, 0], [0, 0], [.25, 0], [.5, .1], [.75, .1], [1, .2]]
        with patch.object(dr, 'native', return_value=points):
            self.m = dr.create_manifest(binary, SPACE, 'morris', 2, 7, 4)
        self.spec = {'parameters': ['x', 'y'], 'responses': ['pressure', 'flow'],
                     'command': [sys.executable, 'worker.py', str(self.path / 'failed-once')],
                     'inputs': {'worker.py': str(self.worker)}, 'deterministic': True,
                     'identity': {'solver_revision': 'fixture', 'configuration_id': 'linear',
                                  'data_id': 'manufactured', 'environment_id': 'test', 'seed': 7}}
        digest, _, _ = local.evaluation_identity(self.spec, self.m)
        self.p = c.make_plan(self.m, OUTPUTS, digest)

    def execute(self, folder=None):
        return local.execute(self.spec, self.m, self.p, self.root,
                             folder or self.shards, 6, 0, workers=3)

    def collect(self, folder=None):
        return c.collect(self.m, self.p, c.read_shards(batches.shard_paths([], folder or self.shards)))

    def attempts(self):
        return len(list(self.root.glob('*/attempt-*')))

    def test_actual_solver_partial_failure_resume_cache_and_deduplication(self):
        a = self.execute()
        self.assertFalse(a['complete'])
        self.assertEqual(a['pending_at_start'], 6)
        self.assertEqual(a['unique_requests'], 5)
        self.assertEqual(a['accepted_rows'], 5)
        self.assertEqual(a['accepted_new_requests'], 4)
        self.assertEqual(a['failures'][0]['row_ids'], [self.m['row_ids'][2]])
        self.assertEqual(a['failures'][0]['phase'], 'solve')
        self.assertEqual(self.attempts(), 5)
        status, table = self.collect()
        self.assertIsNone(table)
        self.assertEqual(status['missing_row_ids'], [self.m['row_ids'][2]])
        b = self.execute()
        self.assertTrue(b['complete'])
        self.assertEqual(b['pending_at_start'], 1)
        self.assertEqual(b['accepted_new_requests'], 1)
        self.assertEqual(self.attempts(), 6)
        status, table = self.collect()
        self.assertTrue(status['complete'])
        self.assertEqual([r['values'] for r in table['rows']],
                         [[x-2*y, -3*x+4*y] for x, y in self.m['points']])
        self.assertEqual(self.execute()['unique_requests'], 0)
        self.assertEqual(self.attempts(), 6)
        other = self.path / 'another-collection'
        other.mkdir()
        hit = self.execute(other)
        self.assertTrue(hit['complete'])
        self.assertEqual(hit['accepted_cache_hits'], 5)
        self.assertEqual(hit['accepted_rows'], 6)
        self.assertEqual(self.attempts(), 6)
        self.assertEqual(self.collect(other)[1], table)

    def test_identity_lock_and_invalid_worker_count(self):
        changed = copy.deepcopy(self.spec)
        changed['deterministic'] = False
        with self.assertRaisesRegex(ValueError, 'deterministic'):
            local.evaluation_identity(changed, self.m)
        self.worker.write_text(WORKER + '\n# changed input\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'evaluation identity'):
            self.execute()
        self.worker.write_text(WORKER, encoding='utf-8')
        lock = self.shards / '.local-execution.lock'
        lock.mkdir()
        with self.assertRaisesRegex(ValueError, 'controller locked'):
            self.execute()
        self.assertTrue(lock.is_dir())
        lock.rmdir()
        for workers in (0, True, 65):
            with self.assertRaisesRegex(ValueError, 'worker count'):
                local.execute(self.spec, self.m, self.p, self.root, self.shards, 6, 0, workers)
        self.assertEqual(self.attempts(), 0)
        self.assertEqual(list(self.shards.iterdir()), [])

    def test_expected_batch_digest_checked_inside_execution_lock(self):
        with patch.object(local.runner,'run',side_effect=AssertionError('unexpected dispatch')):
            with self.assertRaisesRegex(ValueError,'approved pending batch changed'):
                local.execute(self.spec,self.m,self.p,self.root,self.shards,6,0,
                              workers=2,expected_batch_sha256='0'*64)
        self.assertEqual(self.attempts(),0)
        self.assertEqual(list(self.shards.iterdir()),[])

    def test_cli_identity(self):
        m, spec = self.path / 'm.json', self.path / 'spec.json'
        dr.atomic_json(m, self.m)
        dr.atomic_json(spec, self.spec)
        output = subprocess.check_output([sys.executable, str(Path(local.__file__)), 'identity',
                                          '--manifest', str(m), '--spec', str(spec)])
        self.assertEqual(dr.parse(output)['evaluation_sha256'], self.p['evaluation_sha256'])


if __name__ == '__main__':
    unittest.main()
