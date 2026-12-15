import copy
import json
import os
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
import slurm_campaign as campaign
import slurm_sensitivity as slurm
import gui_task as facade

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

    def gui_fixture(self, limit=6):
        self.initialize()
        self.desc = self.path / 'descriptor.json'
        design, plan = self.path / 'design.json', self.path / 'plan.json'
        dr.atomic_json(design, self.m)
        dr.atomic_json(plan, self.p)
        d = dict(schema=facade.DESCRIPTOR, kind='slurm-sensitivity', task_id='study',
                 manifest=str(design), plan=str(plan), root=str(self.root),
                 shards_dir=str(self.folder), approval_sha256='0'*64,
                 retry_states=['FAILED'], max_task_attempts=limit)
        dr.atomic_json(self.desc, d)
        command = [sys.executable, facade.__file__, 'slurm-approval', '--descriptor', str(self.desc)]
        d['approval_sha256'] = json.loads(subprocess.check_output(command))['approval_sha256']
        dr.atomic_json(self.desc, d)
        return d

    def test_gui_dispatch_monitor_retry_harvest(self):
        d = self.gui_fixture()
        before = facade.status(self.desc)
        self.assertEqual(before['allowed_actions'], ['submit'])
        self.assertEqual(before['preview']['budget']['requested'], 5)
        calls = []

        def scheduler(args, **kwargs):
            if args[0] == 'sbatch':
                calls.append(args)
                return str(700 + len(calls))
            self.assertEqual(args[0], 'sacct')
            return '701_1|FAILED|1:0\n701_2|RUNNING|0:0\n' if '701' in args else '702_1|RUNNING|0:0\n'

        with patch.object(facade.cluster, 'subprocess') as backend:
            backend.check_output.side_effect = scheduler
            result = facade.operate(self.desc, 'submit', before['status_sha256'])
            self.assertEqual(result['scheduler_report']['job_id'], '701')
            self.assertEqual(result['status']['budget']['remaining'], 1)
            self.assertEqual(result['status']['allowed_actions'], ['retry'])
            campaign.worker(self.root, 0)
            with self.assertRaisesRegex(ValueError, 'stale'):
                facade.operate(self.desc, 'retry', result['status']['status_sha256'])
            current = facade.status(self.desc)
            self.assertEqual(current['progress']['verified_tasks'], 1)
            retry = facade.operate(self.desc, 'retry', current['status_sha256'])
            self.assertEqual(retry['scheduler_report']['indices'], [1])
            self.assertEqual(retry['status']['allowed_actions'], ['harvest'])
            self.assertEqual(retry['status']['budget']['remaining'], 0)
            for i in range(1, 5):
                campaign.worker(self.root, i)
            done = facade.status(self.desc)
            self.assertEqual(done['status'], 'verified')
            self.assertFalse(done['progress']['collection_complete'])
            result = facade.operate(self.desc, 'harvest', done['status_sha256'])
            self.assertEqual(result['scheduler_report']['new_rows'], 6)
            self.assertTrue(result['status']['progress']['collection_complete'])
            again = facade.operate(self.desc, 'harvest', result['status']['status_sha256'])
            self.assertEqual(again['scheduler_report']['new_rows'], 0)
            self.assertEqual(len(calls), 2)
            dr.atomic_json(self.desc, dict(d, max_task_attempts=7))
            with self.assertRaisesRegex(ValueError, 'approval mismatch'):
                facade.status(self.desc)

    def test_gui_receipt_survives_accounting_outage(self):
        self.gui_fixture()
        before = facade.status(self.desc)
        with patch.object(facade.cluster, 'subprocess') as backend:
            backend.check_output.side_effect = ['987', subprocess.CalledProcessError(1, 'sacct')]
            result = facade.operate(self.desc, 'submit', before['status_sha256'])
            self.assertIsNone(result['status'])
            self.assertTrue(result['refresh_required'])
            self.assertEqual(result['scheduler_report']['job_id'], '987')
            backend.check_output.side_effect = None
            backend.check_output.return_value = ''
            self.assertEqual(facade.status(self.desc)['jobs'], ['987'])
            with self.assertRaisesRegex(ValueError, 'stale'):
                facade.operate(self.desc, 'submit', before['status_sha256'])

    def test_gui_uncertain_requires_matching_job(self):
        self.gui_fixture()
        before = facade.status(self.desc)
        with patch.object(facade.cluster, 'subprocess') as backend:
            backend.check_output.return_value = 'lost'
            with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
                facade.operate(self.desc, 'submit', before['status_sha256'])
            status = facade.status(self.desc)
            self.assertEqual(status['allowed_actions'], ['reconcile'])
            self.assertEqual(status['budget']['reserved'], 5)
            intent, = status['pending_intents']
            token = status['status_sha256']
            with self.assertRaisesRegex(RuntimeError, 'identity'):
                facade.operate(self.desc, 'reconcile', token, job_id='888')
            backend.check_output.side_effect = [
                ''.join(f'999_{i}|eonopt-{intent}|RUNNING\n' for i in range(5)),
                '999_0|RUNNING|0:0\n']
            after = facade.operate(self.desc, 'reconcile', token, job_id='999')['status']
            self.assertEqual(after['jobs'], ['999'])
            self.assertEqual(after['budget'], status['budget'])
            self.assertFalse(after['pending_intents'])
            self.assertEqual(sum(c.args[0][0] == 'sbatch' for c in backend.check_output.call_args_list), 1)

    def test_preview_cli(self):
        self.initialize()
        design, plan = self.path / 'design.json', self.path / 'plan.json'
        dr.atomic_json(design, self.m)
        dr.atomic_json(plan, self.p)
        args = ['--root', str(self.root), '--manifest', str(design),
                '--plan', str(plan), '--max-task-attempts', '4']
        cli = [sys.executable, slurm.__file__]
        value = slurm.preview(self.root, self.m, self.p, 4)
        self.assertEqual(subprocess.check_output(cli + ['preview'] + args).strip(),
                         dr.canonical(value))
        result = subprocess.run(cli + ['dispatch-approved'] + args +
                                ['--preview-sha256', value['preview_sha256']],
                                capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b'budget exceeded', result.stderr)
        self.assertEqual(campaign.load(self.root)[0]['submissions'], [])

    def test_approved_dispatch_budget_and_scheduler_drift(self):
        self.initialize()
        args = (self.root, self.m, self.p)
        path = self.root / 'manifest.json'
        original = path.read_bytes()
        calls = []
        states = ['FAILED', 'RUNNING']

        def query(*args, **kwargs):
            return ''.join(f'321_{i}|{state}|1:0\n' for i, state in enumerate(states))

        def execute(cmd, **kwargs):
            self.assertTrue((self.root / 'controller.lock').is_dir())
            calls.append(cmd)
            return str(320 + len(calls))

        def approve(limit, value, retry=None):
            return slurm.dispatch_approved(*args, limit, value['preview_sha256'], retry,
                                           query=query, execute=execute)

        small = slurm.preview(*args, 4)
        self.assertFalse(small['eligible'])
        self.assertEqual(small['tasks'][0]['row_ids'], self.m['row_ids'][:2])
        self.assertEqual(small['budget']['requested'], 5)
        with self.assertRaisesRegex(ValueError, 'budget exceeded'):
            approve(4, small)
        with self.assertRaisesRegex(ValueError, 'stale'):
            approve(6, small)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(calls, [])
        initial = slurm.preview(*args, 6)
        self.assertEqual(approve(6, initial)['indices'], list(range(5)))
        retry = ['FAILED']
        partial = slurm.preview(*args, 6, retry, query)
        self.assertEqual(partial['budget']['used'], 5)
        self.assertTrue(partial['eligible'])
        after = path.read_bytes()
        states.reverse()
        with self.assertRaisesRegex(ValueError, 'stale'):
            approve(6, partial, retry)
        self.assertEqual(path.read_bytes(), after)
        refreshed = slurm.preview(*args, 6, retry, query)
        self.assertEqual(approve(6, refreshed, retry)['indices'], [1])
        self.assertIn('--array=1%2', calls[-1])
        with self.assertRaisesRegex(ValueError, 'stale'):
            approve(6, refreshed, retry)
        exhausted = slurm.preview(*args, 6, retry, query)
        self.assertEqual(exhausted['budget']['used'], 6)
        self.assertFalse(exhausted['eligible'])
        self.assertEqual(len(calls), 2)

    def test_preview_lock_receipt_and_ambiguous_submission(self):
        self.initialize()
        args = (self.root, self.m, self.p, 5)
        with campaign.exclusive(self.root):
            with self.assertRaisesRegex(RuntimeError, 'locked'):
                slurm.preview(*args)
        value = slurm.preview(*args)
        campaign.worker(self.root, 0)
        with self.assertRaisesRegex(ValueError, 'stale'):
            slurm.dispatch_approved(*args, value['preview_sha256'],
                                    execute=lambda *a, **k: self.fail('stale submission'))
        current = slurm.preview(*args)
        self.assertEqual(current['budget']['requested'], 4)
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            slurm.dispatch_approved(*args, current['preview_sha256'], execute=lambda *a, **k: '')
        with self.assertRaisesRegex(RuntimeError, 'uncertain'):
            slurm.preview(*args, ['FAILED'])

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
