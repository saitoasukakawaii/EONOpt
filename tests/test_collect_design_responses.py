import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import collect_design_responses as c
import design_receipts as dr

CLI = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
SPACE = b'x 0 1 linear\ny 0 1 linear\n'
OUTPUTS = [{'name': 'pressure', 'unit': 'Pa'}, {'name': 'flow', 'unit': 'm3/s'}]


def shard(plan, rows):
    return {'schema': 'eonopt.response-shard.v1',
            'collection_sha256': plan['collection_sha256'], 'rows': rows}


def responses(m):
    return [{'id': key, 'values': [x-2*y, -3*x+4*y]}
            for key, (x, y) in zip(m['row_ids'], m['points'])]


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        binary = self.path / 'binary'
        binary.write_bytes(b'fixture')
        with patch.object(dr, 'native', return_value=[[i/6, i/6] for i in range(6)]):
            self.m = dr.create_manifest(binary, SPACE, 'morris', 2, 7, 4)
        self.plan = c.make_plan(self.m, OUTPUTS, 'a'*64)
        self.rows = responses(self.m)

    def test_partial_then_complete(self):
        status, result = c.collect(self.m, self.plan, [])
        self.assertEqual(status['missing_row_ids'], self.m['row_ids'])
        self.assertIsNone(result)
        a = shard(self.plan, self.rows[2:5])
        b = shard(self.plan, self.rows[:3] + self.rows[5:])
        status, result = c.collect(self.m, self.plan, [a])
        self.assertEqual(status['received'], 3)
        self.assertEqual(status['missing_row_ids'], [self.m['row_ids'][i] for i in (0, 1, 5)])
        self.assertIsNone(result)
        status, result = c.collect(self.m, self.plan, [b, a])
        self.assertTrue(status['complete'])
        self.assertEqual(status['retry_rows'], 1)
        self.assertEqual(result['rows'], self.rows)
        self.assertEqual(dr.canonical(result), dr.canonical(c.collect(self.m, self.plan, [a, b])[1]))
        self.assertEqual(status['responses_sha256'], dr.digest(dr.canonical(result)))
        self.assertEqual(dr.ordered_table(self.m, result)[1], [r['values'] for r in self.rows])

    def test_reject_bad_shards_and_retries(self):
        original = shard(self.plan, self.rows[:2])
        for action in ('foreign', 'unknown', 'duplicate', 'width', 'bool', 'nan', 'overflow', 'empty'):
            with self.subTest(action=action):
                bad = copy.deepcopy(original)
                if action == 'foreign': bad['collection_sha256'] = 'b'*64
                if action == 'unknown': bad['rows'][0]['id'] = 'b'*64
                if action == 'duplicate': bad['rows'][1]['id'] = bad['rows'][0]['id']
                if action == 'width': bad['rows'][0]['values'].pop()
                if action == 'bool': bad['rows'][0]['values'][0] = True
                if action == 'nan': bad['rows'][0]['values'][0] = float('nan')
                if action == 'overflow': bad['rows'][0]['values'][0] = 10**400
                if action == 'empty': bad['rows'] = []
                with self.assertRaises(ValueError):
                    c.collect(self.m, self.plan, [bad])
        conflicting = copy.deepcopy(original)
        conflicting['rows'][0]['values'][0] += 1
        for sequence in ([original, conflicting], [conflicting, original]):
            with self.assertRaisesRegex(ValueError, 'conflicting retry'):
                c.collect(self.m, self.plan, sequence)
        with patch.object(c, 'MAX_RETRY_CELLS', 4):
            with self.assertRaisesRegex(ValueError, 'aggregate retry'):
                c.collect(self.m, self.plan, [original, original])

    def test_identity_and_metadata(self):
        for key in ('evaluation_sha256', 'outputs', 'collection_sha256'):
            bad = copy.deepcopy(self.plan)
            if key == 'outputs': bad[key].reverse()
            else: bad[key] = 'b'*64
            with self.assertRaisesRegex(ValueError, 'plan mismatch'):
                c.collect(self.m, bad, [])
        m = copy.deepcopy(self.m)
        m['row_ids'].reverse()
        with self.assertRaisesRegex(ValueError, 'row identity'):
            c.make_plan(m, OUTPUTS, 'a'*64)
        m = copy.deepcopy(self.m)
        m['points'][0][0] += .1
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            c.make_plan(m, OUTPUTS, 'a'*64)
        for outputs in ([], [OUTPUTS[0], OUTPUTS[0]], [{'name': ' x', 'unit': '1'}]):
            with self.assertRaises(ValueError):
                c.make_plan(self.m, outputs, 'a'*64)

    def test_cli_preserves_previous_result(self):
        m, plan, outputs, out = [self.path / x for x in ('m.json', 'p.json', 'o.json', 'result.json')]
        folder = self.path / 'shards'
        folder.mkdir()
        dr.atomic_json(m, self.m)
        dr.atomic_json(outputs, OUTPUTS)
        dr.atomic_json(out, {'previous': 1})
        tool = [sys.executable, str(Path(c.__file__))]
        common = ['--manifest', str(m)]
        subprocess.run(tool + ['prepare', *common, '--outputs', str(outputs),
                               '--evaluation-sha256', 'a'*64, '--output', str(plan)], check=True)
        self.assertEqual(c.read_json(plan), self.plan)
        args = [*common, '--plan', str(plan), '--shards-dir', str(folder)]
        a, b = folder / 'a.json', folder / 'b.json'
        dr.atomic_json(a, shard(self.plan, self.rows[:3]))
        status = subprocess.check_output(tool + ['status', *args])
        self.assertFalse(dr.parse(status)['complete'])
        proc = subprocess.run(tool + ['collect', *args, '--output', str(out)], capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(c.read_json(out), {'previous': 1})
        dr.atomic_json(b, shard(self.plan, self.rows[3:]))
        subprocess.run(tool + ['collect', *args, '--output', str(out)], check=True)
        self.assertEqual(c.read_json(out)['rows'], self.rows)
        old = out.read_bytes()
        dr.atomic_json(b, shard(self.plan, [self.rows[0], self.rows[0]]))
        proc = subprocess.run(tool + ['collect', *args, '--output', str(out)], capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(out.read_bytes(), old)

    @unittest.skipIf(CLI is None, 'native CLI not supplied')
    def test_native_replay(self):
        for method, count, levels in [('morris', 6, 4), ('sobol', 4000, None)]:
            m = dr.create_manifest(CLI, SPACE, method, count, 72, levels)
            p = c.make_plan(m, OUTPUTS, 'a'*64)
            rows = responses(m)
            status, merged = c.collect(m, p, [shard(p, rows[1::2]), shard(p, rows[::2])])
            self.assertTrue(status['complete'])
            result = dr.replay(CLI, SPACE, m, merged)
            direct = dr.replay(CLI, SPACE, m, dict(merged, rows=rows))
            self.assertEqual(result, direct)
            a, b = [x['indices'] for x in result['outputs']]
            if method == 'morris':
                for x, y in zip(a['mean'] + b['mean'], [1, -2, -3, 4]):
                    self.assertAlmostEqual(x, y, places=12)
            else:
                self.assertAlmostEqual(a['total'][0], .2, delta=.06)
                self.assertAlmostEqual(b['total'][0], .36, delta=.06)


if __name__ == '__main__':
    unittest.main()
