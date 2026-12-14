import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import collect_design_responses as collection
import design_receipts as dr
import sensitivity_delivery as delivery
import sensitivity_extension as extension
import sensitivity_audit as sa

CLI = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
SPACE = b'x 0 1 linear\ny 0 1 linear\n'
OUTPUTS = [{'name': 'pressure', 'unit': 'Pa'}, {'name': 'volume', 'unit': 'mL'}]


def blocks(a, b):
    return a + b + [[y[0], x[1]] for x, y in zip(a, b)] + [[x[0], y[1]] for x, y in zip(a, b)]


def responses(m):
    return [{'id': key, 'values': [x + 2*y, 3*x - y]}
            for key, (x, y) in zip(m['row_ids'], m['points'])]


class ExtensionIntegration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.cli = self.folder / 'binary'
        self.cli.write_bytes(b'fixture')
        a, b = [[0,0],[1,1],[.25,.75]], [[1,1],[0,0],[.75,.25]]
        self.old, self.new = blocks(a[:2], b[:2]), blocks(a, b)
        with patch.object(dr, 'native', return_value=self.old):
            self.manifest = dr.create_manifest(self.cli, SPACE, 'sobol', 2, 7)
        self.plan = collection.make_plan(self.manifest, OUTPUTS, 'a'*64)
        self.rows = responses(self.manifest)
        native = {'row_count':8,'response_count':2,'results':[
            {'first':[1/9,7/9],'total':[2/9,8/9],'variance':2.25},
            {'first':[.5,-3.5],'total':[4.5,.5],'variance':1.}]}
        with patch.object(dr, 'native', side_effect=[self.old, native]):
            self.receipt = delivery.finalize(self.cli, SPACE, self.manifest, self.plan,
                                             [extension.shard(self.plan, self.rows)])

    def extend(self, shards=None, receipt=None, budget=4):
        if shards is None:
            shards = [extension.shard(self.plan, self.rows)]
        if receipt is None:
            receipt = self.receipt
        with patch.object(dr, 'native', return_value=self.new) as native:
            result = extension.extend(self.cli, SPACE, self.manifest, self.plan, shards,
                                      receipt, 3, budget)
            native.assert_called_once()
            return result

    def test_reuse_identity_and_partition(self):
        a = self.extend()
        b = self.extend([extension.shard(self.plan, self.rows[3:]),
                         extension.shard(self.plan, self.rows[:4])])
        self.assertEqual(a, b)
        receipt = a['extension.json']
        self.assertEqual((receipt['reused_rows'], receipt['pending_rows']), (8, 4))
        self.assertEqual(receipt['evaluation_sha256'], self.plan['evaluation_sha256'])
        self.assertNotEqual(receipt['design_sha256'], self.manifest['design_sha256'])
        body = dict(receipt)
        self.assertEqual(body.pop('extension_sha256'), extension.digest(body))
        m, p, reused = a['manifest.json'], a['plan.json'], a['shards/reused.json']
        status, result = collection.collect(m, p, [reused])
        self.assertIsNone(result)
        self.assertEqual(status['missing_row_ids'], [m['row_ids'][i] for i in (2,5,8,11)])
        missing = set(status['missing_row_ids'])
        fresh = extension.shard(p, [r for r in responses(m) if r['id'] in missing])
        status, result = collection.collect(m, p, [fresh, reused])
        self.assertTrue(status['complete'])
        self.assertEqual(result['rows'], responses(m))

    def test_fail_closed(self):
        with patch.object(dr, 'native', side_effect=AssertionError('unexpected native call')):
            with self.assertRaisesRegex(ValueError, 'budget'):
                extension.extend(self.cli, SPACE, self.manifest, self.plan,
                                 [extension.shard(self.plan, self.rows)], self.receipt, 3, 3)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                extension.extend(self.cli, SPACE, self.manifest, self.plan,
                                 [extension.shard(self.plan, self.rows[:1])], self.receipt, 3, 4)
            forged = copy.deepcopy(self.receipt)
            forged['sensitivity']['outputs'][0]['indices']['first'][0] = .8
            forged['sensitivity_sha256'] = extension.digest(forged['sensitivity'])
            forged.pop('delivery_sha256')
            forged['delivery_sha256'] = extension.digest(forged)
            with self.assertRaisesRegex(ValueError, 'independent sobol'):
                extension.extend(self.cli, SPACE, self.manifest, self.plan,
                                 [extension.shard(self.plan, self.rows)], forged, 3, 4)
            self.cli.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'CLI identity'):
                extension.extend(self.cli, SPACE, self.manifest, self.plan,
                                 [extension.shard(self.plan, self.rows)], self.receipt, 3, 4)

    def test_workspace_no_clobber_and_verify(self):
        files = self.extend()
        root = self.folder / 'next'
        extension.publish(root, SPACE, files)
        self.assertEqual(extension.verify_workspace(root, SPACE, files), files['extension.json'])
        original = (root / 'extension.json').read_bytes()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            extension.publish(root, SPACE, files)
        self.assertEqual((root / 'extension.json').read_bytes(), original)
        # Later results do not affect verification of the inherited artifacts.
        (root / 'shards/later.json').write_text('{}', encoding='ascii')
        extension.verify_workspace(root, SPACE, files)
        bad = copy.deepcopy(files['shards/reused.json'])
        bad['rows'][0]['values'][0] += 1
        dr.atomic_json(root / 'shards/reused.json', bad)
        with self.assertRaisesRegex(ValueError, 'artifact mismatch'):
            extension.verify_workspace(root, SPACE, files)

    @unittest.skipIf(CLI is None, 'native CLI not supplied')
    def test_native_nested_growth(self):
        space = b'x 1 1000 log\ny -1 2 linear\n'
        for method, count, new_count, levels in [('sobol',32,64,None),('morris',8,16,6)]:
            m = dr.create_manifest(CLI, space, method, count, 42, levels)
            p = collection.make_plan(m, OUTPUTS, 'b'*64)
            def values(manifest):
                result = []
                for key,(x,y) in zip(manifest['row_ids'], manifest['points']):
                    u, v = math.log(x)/math.log(1000.), (y+1)/3
                    result.append({'id': key, 'values': [2*u-3*v, u*v]})
                return result
            old = [extension.shard(p, values(m))]
            receipt = delivery.finalize(CLI, space, m, p, old)
            budget = (new_count-count)*(len(m['parameters']) + (2 if method=='sobol' else 1))
            files = extension.extend(CLI, space, m, p, old, receipt, new_count, budget)
            nm, np = files['manifest.json'], files['plan.json']
            reuse = files['shards/reused.json']
            status, _ = collection.collect(nm, np, [reuse])
            missing = set(status['missing_row_ids'])
            self.assertEqual(len(missing), budget)
            fresh = extension.shard(np, [r for r in values(nm) if r['id'] in missing])
            full = extension.shard(np, values(nm))
            merged = delivery.finalize(CLI, space, nm, np, [reuse, fresh])
            self.assertEqual(merged, delivery.finalize(CLI, space, nm, np, [full]))
            self.assertTrue(sa.audit(space, nm, np, [reuse, fresh], merged)['passed'])


if __name__ == '__main__':
    unittest.main()
