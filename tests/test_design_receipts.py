import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import design_receipts as dr

CLI = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
SPACE = b'x 0 1 linear\ny 0 1 linear\n'


def responses(m):
    return {'schema': 'eonopt.responses.v1', 'design_sha256': m['design_sha256'],
            'outputs': [{'name': 'a', 'unit': 'Pa'}, {'name': 'b', 'unit': 'm3/s'}],
            'rows': [{'id': key, 'values': [x-2*y, -3*x+4*y]}
                     for key, (x, y) in reversed(list(zip(m['row_ids'], m['points'])))]}


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.binary = Path(self.tmp.name) / 'binary'
        self.binary.write_bytes(b'fixture')
        points = [[i/6, i/6] for i in range(6)]
        with patch.object(dr, 'native', return_value=points):
            self.m = dr.create_manifest(self.binary, SPACE, 'morris', 2, 7, 4)
        self.r = responses(self.m)

    def test_reorder_and_invalid(self):
        meta, table = dr.ordered_table(self.m, self.r)
        self.assertEqual(meta, self.r['outputs'])
        self.assertEqual(table, [r['values'] for r in reversed(self.r['rows'])])
        cases = []
        for action in ('duplicate', 'unknown', 'missing', 'wrong_design', 'bool', 'nan', 'duplicate_output'):
            r = copy.deepcopy(self.r)
            if action == 'duplicate': r['rows'][1]['id'] = r['rows'][0]['id']
            if action == 'unknown': r['rows'][0]['id'] = '0'*64
            if action == 'missing': r['rows'].pop()
            if action == 'wrong_design': r['design_sha256'] = '0'*64
            if action == 'bool': r['rows'][0]['values'][0] = True
            if action == 'nan': r['rows'][0]['values'][0] = float('nan')
            if action == 'duplicate_output': r['outputs'][1]['name'] = r['outputs'][0]['name']
            cases.append(r)
        for r in cases:
            with self.assertRaises(ValueError): dr.ordered_table(self.m, r)
        with self.assertRaises(ValueError): dr.parse(b'{"a":1,"a":2}')
        with self.assertRaises(ValueError): dr.parse(b'[NaN]')

    def test_manifest_tamper(self):
        changed = copy.deepcopy(self.m)
        changed['points'][0][0] += .1
        with patch.object(dr, 'native', return_value=self.m['points']):
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                dr.replay(self.binary, SPACE, changed, self.r)
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                dr.replay(self.binary, SPACE + b'#changed\n', self.m, self.r)
            self.binary.write_bytes(b'new binary')
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                dr.replay(self.binary, SPACE, self.m, self.r)

    def test_atomic_and_bounds(self):
        p = Path(self.tmp.name) / 'out.json'
        dr.atomic_json(p, {'previous': 1})
        with self.assertRaises(ValueError): dr.atomic_json(p, {'bad': float('nan')})
        self.assertEqual(dr.parse(p.read_bytes()), {'previous': 1})
        with patch.object(dr, 'native') as call:
            with self.assertRaises(ValueError):
                dr.create_manifest(self.binary, SPACE, 'sobol', dr.MAX_ROWS, 7)
            call.assert_not_called()

    @unittest.skipIf(CLI is None, 'native CLI not supplied')
    def test_native(self):
        for method, count, levels in [('morris', 5, 4), ('sobol', 4000, None)]:
            m = dr.create_manifest(CLI, SPACE, method, count, 72, levels)
            r = responses(m)
            result = dr.replay(CLI, SPACE, m, r)
            self.assertEqual(result['row_count'], len(m['row_ids']))
            self.assertEqual([x['name'] for x in result['outputs']], ['a', 'b'])
            a, b = [x['indices'] for x in result['outputs']]
            if method == 'morris':
                for x, y in zip(a['mean'] + b['mean'], [1, -2, -3, 4]):
                    self.assertAlmostEqual(x, y, places=12)
            else:
                self.assertAlmostEqual(a['total'][0], .2, delta=.06)
                self.assertAlmostEqual(b['total'][0], .36, delta=.06)
            r['rows'][0]['id'] = r['rows'][1]['id']
            with self.assertRaisesRegex(ValueError, 'duplicate row id'):
                dr.replay(CLI, SPACE, m, r)


if __name__ == '__main__':
    unittest.main()
