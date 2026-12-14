import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import sensitivity_batches as batches
import collect_design_responses as c
import design_receipts as dr

CLI = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
SPACE = b'x 0 1 linear\ny 0 1 linear\n'
OUTPUTS = [{'name': 'pressure', 'unit': 'Pa'}, {'name': 'flow', 'unit': 'm3/s'}]


def result(batch):
    return {'schema': 'eonopt.batch-result.v1', 'batch_sha256': batch['batch_sha256'],
            'rows': [{'id': row['id'], 'values': [x-2*y, -3*x+4*y]}
                     for row in reversed(batch['rows']) for x, y in [row['point']]]}


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        binary = self.path / 'fixture'
        binary.write_bytes(b'fixture')
        with patch.object(dr, 'native', return_value=[[i/6, i/6] for i in range(6)]):
            self.m = dr.create_manifest(binary, SPACE, 'morris', 2, 7, 4)
        self.p = c.make_plan(self.m, OUTPUTS, 'a'*64)

    def test_stable_intervals_partial_and_resume(self):
        first = batches.pending(self.m, self.p, [], 4, 0)
        second = batches.pending(self.m, self.p, [], 4, 1)
        self.assertEqual([row['id'] for row in first['rows']], self.m['row_ids'][:4])
        self.assertEqual([row['id'] for row in second['rows']], self.m['row_ids'][4:])
        partial = result(first)
        partial['rows'] = partial['rows'][:2]
        a = batches.accept(self.m, self.p, first, partial)
        self.assertEqual([row['id'] for row in a['rows']], self.m['row_ids'][2:4])
        resumed = batches.pending(self.m, self.p, [a], 4, 0)
        self.assertEqual([row['id'] for row in resumed['rows']], self.m['row_ids'][:2])
        self.assertEqual(second, batches.pending(self.m, self.p, [a], 4, 1))
        b = batches.accept(self.m, self.p, resumed, result(resumed))
        d = batches.accept(self.m, self.p, second, result(second))
        status, table = c.collect(self.m, self.p, [d, a, b, a])
        self.assertTrue(status['complete'])
        self.assertEqual(status['retry_rows'], 2)
        self.assertEqual([row['id'] for row in table['rows']], self.m['row_ids'])
        self.assertEqual(batches.pending(self.m, self.p, [a, b, d], 4, 0)['rows'], [])

    def test_tamper_foreign_duplicate_and_bounds(self):
        batch = batches.pending(self.m, self.p, [], 3, 0)
        for size, index in [(0, 0), (True, 0), (10001, 0), (3, -1), (3, 2), (3, True)]:
            with self.assertRaises(ValueError):
                batches.pending(self.m, self.p, [], size, index)
        bad = copy.deepcopy(batch)
        bad['rows'][0]['point'][0] += .01
        bad = batches.signed_batch({k: v for k, v in bad.items() if k != 'batch_sha256'})
        with self.assertRaisesRegex(ValueError, 'batch identity'):
            batches.accept(self.m, self.p, bad, result(batch))
        for action in ('foreign', 'duplicate', 'nan', 'width', 'wrong_digest', 'empty'):
            with self.subTest(action=action):
                bad = result(batch)
                if action == 'foreign': bad['rows'][0]['id'] = self.m['row_ids'][-1]
                if action == 'duplicate': bad['rows'][1] = bad['rows'][0]
                if action == 'nan': bad['rows'][0]['values'][0] = float('nan')
                if action == 'width': bad['rows'][0]['values'].pop()
                if action == 'wrong_digest': bad['batch_sha256'] = 'b'*64
                if action == 'empty': bad['rows'] = []
                with self.assertRaises(ValueError):
                    batches.accept(self.m, self.p, batch, bad)

    def test_cli_publish_and_preserve(self):
        m, p, task, values = [self.path / name for name in ('m.json','p.json','task.json','values.json')]
        folder = self.path / 'shards'
        folder.mkdir()
        output = folder / 'a.json'
        dr.atomic_json(m, self.m)
        dr.atomic_json(p, self.p)
        command = [sys.executable, str(Path(batches.__file__))]
        common = ['--manifest', str(m), '--plan', str(p)]
        subprocess.run(command + ['pending', *common, '--batch-size', '3',
                       '--batch-index', '0', '--shards-dir', str(folder),
                       '--output', str(task)], check=True)
        batch = c.read_json(task)
        dr.atomic_json(values, result(batch))
        args = ['accept', *common, '--batch', str(task), '--result', str(values),
                '--output', str(output)]
        subprocess.run(command + args, check=True)
        original = output.read_bytes()
        subprocess.run(command + args, check=True)
        changed = result(batch)
        changed['rows'][0]['values'][0] += 1
        dr.atomic_json(values, changed)
        self.assertNotEqual(subprocess.run(command + args, capture_output=True).returncode, 0)
        self.assertEqual(output.read_bytes(), original)
        self.assertEqual(list(folder.iterdir()), [output])

    @unittest.skipIf(CLI is None, 'native CLI not supplied')
    def test_native_morris_batches(self):
        m = dr.create_manifest(CLI, SPACE, 'morris', 6, 72, 4)
        p = c.make_plan(m, OUTPUTS, 'a'*64)
        shards = []
        for i in reversed(range((len(m['row_ids']) + 4) // 5)):
            batch = batches.pending(m, p, shards, 5, i)
            shards.append(batches.accept(m, p, batch, result(batch)))
        status, table = c.collect(m, p, shards)
        self.assertTrue(status['complete'])
        replay = dr.replay(CLI, SPACE, m, table)
        a, b = [row['indices']['mean'] for row in replay['outputs']]
        for got, expected in zip(a + b, [1, -2, -3, 4]):
            self.assertAlmostEqual(got, expected, places=12)


if __name__ == '__main__':
    unittest.main()
