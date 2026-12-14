import copy
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import gui_view as gui


class Contract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.request = self.root/'request.json'
        self.output = self.root/'view.json'
        (self.root/'job').mkdir()
        self.spec = {'schema': gui.REQUEST, 'kind': 'inverse-task', 'evidence': {'root': 'job'}}
        self.write(self.request, self.spec)

    def write(self, path, value):
        path.write_bytes(gui.canonical(value))

    def payload(self, kind):
        body = {'schema': gui.PROVIDERS[kind][1], 'qualification': 'fixture_only',
                'scope': 'not clinical', 'values': [-.2, None, 1.4]}
        return dict(body, view_sha256=gui.digest(body))

    def test_lossless_envelope_and_reaudit(self):
        payload = self.payload('inverse-task')
        with patch.object(gui, 'audit_payload', return_value=payload) as audit:
            v = gui.build(self.request, self.output)
            self.assertEqual(v['payload'], payload)
            self.assertEqual(v['qualification'], 'fixture_only')
            gui.publish(self.output, v)
            self.assertEqual(gui.verify(self.request, self.output), v)
            self.assertEqual(audit.call_count, 2)
            audit.assert_called_with('inverse-task', {'root': (self.root/'job').resolve()})
            forged = copy.deepcopy(v)
            forged['payload']['values'][0] = .9
            forged['payload'].pop('view_sha256')
            forged['payload']['view_sha256'] = gui.digest(forged['payload'])
            forged.pop('envelope_sha256')
            forged['envelope_sha256'] = gui.digest(forged)
            self.write(self.output, forged)
            with self.assertRaisesRegex(ValueError, 'recomputed evidence'):
                gui.verify(self.request, self.output)

    def test_schema_digest_and_scope(self):
        for kind in gui.PROVIDERS:
            payload = self.payload(kind)
            self.assertEqual(gui.envelope(kind, payload)['kind'], kind)
            payload['values'][0] = 7
            with self.assertRaisesRegex(ValueError, 'provider digest'):
                gui.envelope(kind, payload)
        with self.assertRaisesRegex(ValueError, 'provider schema'):
            gui.envelope('inverse-task', self.payload('sensitivity'))
        payload = self.payload('inverse-task')
        payload.pop('scope')
        with self.assertRaisesRegex(ValueError, 'provider scope'):
            gui.envelope('inverse-task', payload)

    def test_request_strict_and_aliases(self):
        for out in (self.request, self.root/'job'/'view.json'):
            with self.assertRaises(ValueError):
                gui.resolve_request(self.request, out)
        self.spec['evidence']['command'] = 'forbidden'
        self.write(self.request, self.spec)
        with self.assertRaisesRegex(ValueError, 'evidence fields'):
            gui.resolve_request(self.request, self.output)
        self.request.write_text('{"schema":1,"schema":2}', encoding='ascii')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            gui.resolve_request(self.request, self.output)
        self.spec['kind'] = 'arbitrary_module'
        self.write(self.request, self.spec)
        with self.assertRaisesRegex(ValueError, 'invalid view request'):
            gui.resolve_request(self.request, self.output)

    def test_sensitivity_and_joint_paths(self):
        for name in ('space', 'manifest', 'plan', 'receipt', 'sampling', 'summary', 'rows'):
            (self.root/name).write_text('{}', encoding='ascii')
        (self.root/'shards').mkdir()
        e = {k:k for k in ('space', 'manifest', 'plan', 'receipt', 'sampling')}
        e['shards_dir'] = 'shards'
        self.write(self.request, dict(self.spec, kind='sensitivity', evidence=e))
        kind, args = gui.resolve_request(self.request, self.output)
        self.assertEqual(kind, 'sensitivity')
        self.assertEqual(args['sampling'], self.root/'sampling')
        with self.assertRaisesRegex(ValueError, 'aliases evidence'):
            gui.resolve_request(self.request, self.root/'shards'/'view.json')
        self.write(self.request, dict(self.spec, kind='joint-periodic', evidence={'summary':'summary','rows':'rows'}))
        self.assertEqual(gui.resolve_request(self.request, self.output)[1],
                         {'summary':self.root/'summary','rows':self.root/'rows'})

    def test_atomic_no_clobber_and_relocation(self):
        with patch.object(gui, 'audit_payload', return_value=self.payload('inverse-task')):
            v = gui.build(self.request, self.output)
            gui.publish(self.output, v)
            with self.assertRaises(FileExistsError):
                gui.publish(self.output, {})
            relocated = self.root/'relocated workspace'
            relocated.mkdir()
            shutil.copytree(self.root/'job', relocated/'job')
            shutil.copyfile(self.request, relocated/'request.json')
            shutil.copyfile(self.output, relocated/'view.json')
            self.assertEqual(gui.verify(relocated/'request.json', relocated/'view.json'), v)
        with patch.object(gui, 'audit_payload', side_effect=ValueError('audit failed')):
            with self.assertRaisesRegex(ValueError, 'audit failed'):
                gui.build(self.request, self.output)
        self.assertEqual(gui.read(self.output, gui.VIEW_LIMIT), v)

    def test_unavailable_provider(self):
        with patch.object(gui.importlib.util, 'find_spec', return_value=None):
            self.assertFalse(any(p['module_discoverable'] for p in gui.capabilities()['providers']))
            with self.assertRaisesRegex(ValueError, 'provider unavailable'):
                gui.provider('joint-periodic')


if __name__ == '__main__':
    unittest.main()
