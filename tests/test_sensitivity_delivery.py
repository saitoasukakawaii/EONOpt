import copy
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

CLI = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
SPACE = b'x 0 1 linear\ny 0 1 linear\n'
OUTPUTS = [{'name': 'pressure', 'unit': 'Pa'}, {'name': 'flow', 'unit': 'm3/s'}]
POINTS = [[i/6, i/6] for i in range(6)]
NATIVE = {'row_count': 6, 'response_count': 2, 'results': [
    {'mean': [1, -2], 'mean_absolute': [1, 2], 'standard_deviation': [0, 0]},
    {'mean': [-3, 4], 'mean_absolute': [3, 4], 'standard_deviation': [0, 0]},
]}


def rows(m):
    return [{'id': key, 'values': [x-2*y, -3*x+4*y]}
            for key, (x, y) in zip(m['row_ids'], m['points'])]


def shard(plan, items):
    return {'schema': 'eonopt.response-shard.v1',
            'collection_sha256': plan['collection_sha256'], 'rows': items}


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cli = self.path / 'binary'
        self.cli.write_bytes(b'fixture')
        with patch.object(dr, 'native', return_value=POINTS):
            self.m = dr.create_manifest(self.cli, SPACE, 'morris', 2, 7, 4)
        self.p = collection.make_plan(self.m, OUTPUTS, 'a'*64)
        self.rows = rows(self.m)

    def finish(self, parts, plan=None):
        with patch.object(dr, 'native', side_effect=[POINTS, NATIVE]):
            return delivery.finalize(self.cli, SPACE, self.m,
                                     plan or self.p, parts)

    def test_partition_retry_invariance(self):
        a, b = shard(self.p, self.rows[:4]), shard(self.p, self.rows[3:])
        result = self.finish([a, b])
        self.assertEqual(result, self.finish([b, a, a]))
        self.assertEqual(result, self.finish([shard(self.p, self.rows)]))
        self.assertEqual(result['evaluation_sha256'], 'a'*64)
        self.assertEqual(result['collection_sha256'], self.p['collection_sha256'])
        self.assertEqual(result['sensitivity_sha256'],
                         dr.digest(dr.canonical(result['sensitivity'])))
        body = dict(result)
        key = body.pop('delivery_sha256')
        self.assertEqual(key, dr.digest(dr.canonical(body)))

    def test_evaluation_binding_and_tampered_receipt(self):
        original = self.finish([shard(self.p, self.rows)])
        other = collection.make_plan(self.m, OUTPUTS, 'b'*64)
        changed = self.finish([shard(other, self.rows)], other)
        self.assertEqual(original['sensitivity'], changed['sensitivity'])
        self.assertNotEqual(original['delivery_sha256'], changed['delivery_sha256'])
        parts = [shard(self.p, self.rows)]
        with patch.object(dr, 'native', side_effect=[POINTS, NATIVE]):
            self.assertEqual(delivery.verify(self.cli, SPACE, self.m,
                                           self.p, parts, original), original)
        # A self-consistent hash alone is not verification.
        forged = copy.deepcopy(original)
        forged['evaluation_sha256'] = 'b'*64
        del forged['delivery_sha256']
        forged['delivery_sha256'] = dr.digest(dr.canonical(forged))
        with patch.object(dr, 'native', side_effect=[POINTS, NATIVE]):
            with self.assertRaisesRegex(ValueError, 'delivery mismatch'):
                delivery.verify(self.cli, SPACE, self.m, self.p, parts, forged)

    def test_partial_conflict_no_native_replay(self):
        conflict = copy.deepcopy(self.rows[0])
        conflict['values'][0] += 1
        with patch.object(dr, 'native') as native:
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                delivery.finalize(self.cli, SPACE, self.m, self.p,
                                  [shard(self.p, self.rows[:1])])
            with self.assertRaisesRegex(ValueError, 'conflicting retry'):
                delivery.finalize(self.cli, SPACE, self.m, self.p,
                                  [shard(self.p, self.rows), shard(self.p, [conflict])])
            native.assert_not_called()

    def test_cli_preserves_output_and_blocks_shard_directory(self):
        space = self.path / 'space.txt'
        space.write_bytes(SPACE)
        manifest, plan, output = [self.path / x for x in ('m.json', 'p.json', 'out.json')]
        folder = self.path / 'shards'
        folder.mkdir()
        dr.atomic_json(manifest, self.m)
        dr.atomic_json(plan, self.p)
        dr.atomic_json(folder / 'a.json', shard(self.p, self.rows[:1]))
        dr.atomic_json(output, {'previous': True})
        args = [sys.executable, str(Path(delivery.__file__)), 'finalize',
                '--cli', str(self.cli), '--space', str(space),
                '--manifest', str(manifest), '--plan', str(plan),
                '--shards-dir', str(folder), '--output']
        old = output.read_bytes()
        proc = subprocess.run(args + [str(output)], capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('incomplete', proc.stderr)
        self.assertEqual(output.read_bytes(), old)
        proc = subprocess.run(args + [str(folder / 'delivery.json')],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('output inside shards directory', proc.stderr)
        self.assertFalse((folder / 'delivery.json').exists())

    @unittest.skipIf(CLI is None, 'native CLI not supplied')
    def test_actual_native_delivery(self):
        for method, count, levels in [('morris', 6, 4), ('sobol', 4000, None)]:
            m = dr.create_manifest(CLI, SPACE, method, count, 72, levels)
            plan = collection.make_plan(m, OUTPUTS, 'a'*64)
            data = rows(m)
            parts = [shard(plan, data[1::2]), shard(plan, data[::2])]
            receipt = delivery.finalize(CLI, SPACE, m, plan, parts)
            self.assertEqual(receipt, delivery.verify(CLI, SPACE, m, plan,
                                                      reversed(parts), receipt))
            a, b = [x['indices'] for x in receipt['sensitivity']['outputs']]
            if method == 'morris':
                for x, y in zip(a['mean'] + b['mean'], [1, -2, -3, 4]):
                    self.assertAlmostEqual(x, y, places=12)
            else:
                self.assertAlmostEqual(a['total'][0], .2, delta=.06)
                self.assertAlmostEqual(b['total'][0], .36, delta=.06)


if __name__ == '__main__':
    unittest.main()
