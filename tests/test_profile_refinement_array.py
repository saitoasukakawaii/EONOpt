"""Round barriers, replay and local/Slurm handoff on a real process fixture."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import inverse_task as task
import profile_likelihood as profile
import profile_refinement_array as controller
import profile_regions as regions
import profile_sweep as sweep
import test_inverse_task_integration as inverse


class RefinementArray(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='refinement array ')
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name).resolve()
        self.parent, self.root = self.path/'profile', self.path/'new points'
        self.problem, self.model = inverse.TaskIntegration().fixture(self.path)

    def plan(self, joint=False):
        axes, start = {'x': [1.,1.4,1.8]}, [1.4]
        if joint:
            self.model.write_text("import json\np=json.load(open('parameters.json'))\n"
                                  "json.dump({'responses':[p['x'],p['y']]},open('responses.json','w'))\n")
            config = task.read(self.problem)
            config['parameters'].append(dict(config['parameters'][0], name='y'))
            for e in config['experiments']:
                file = self.path/e['spec']
                task.write(file, dict(task.read(file), parameters=['x','y'], responses=['a','b'], threads=2))
                e.update(observed=[1.4,1.4], sigma=[.1,.1])
            task.write(self.problem, config)
            axes, start = {'x':[1.4,1.8], 'y':[1.4,1.8]}, [1.4,1.4]
        request = dict(schema=profile.REQUEST, axes=axes, starts=[start], cutoff=4.,
                       max_model_callbacks=44)
        approval = profile.preview(self.problem, request)[0]['plan_sha256']
        profile.execute(self.problem, request, self.parent, approval)
        return regions.preview(self.parent, [.1,.1] if joint else .01, 3,
                               5 if joint else 6, cutoffs=[1.,4.,25.])[0]

    def test_restart_rounds_and_serial_equivalence(self):
        spec = self.plan()
        task.write(self.path/'plan.json', spec)
        cmd = [sys.executable, controller.__file__]
        first = json.loads(subprocess.check_output(cmd + [
            'prepare','--root',str(self.root),'--plan',str(self.path/'plan.json'),
            '--expected-plan-sha256',spec['plan_sha256']]))
        self.assertEqual(first['pending'], [0,1])
        token = first['array']['array_sha256']
        partial = controller.local(self.root, first['status_sha256'], 1)
        self.assertEqual(partial['pending'], [1])
        with self.assertRaisesRegex(ValueError, 'stale'):
            controller.script(self.root, first['status_sha256'], 1)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            controller.advance(self.root, partial['status_sha256'])
        with patch.object(controller.runner, 'run', side_effect=AssertionError('duplicate dispatch')):
            controller.worker(self.root, 0, token)
        self.assertIn('--array=1%1', controller.script(self.root, partial['status_sha256'], 1))
        ready = controller.local(self.root, partial['status_sha256'], 20)
        state = controller.advance(self.root, ready['status_sha256'])
        self.assertFalse(state['published'])
        self.assertEqual(state['array']['round'], 2)
        self.assertEqual(state['array']['offset'], 2)
        with self.assertRaisesRegex(ValueError, 'stale'):
            controller.worker(self.root, 0, token)
        path = controller.array.part_path(self.root, 0)
        original = path.read_bytes()
        forged = task.read(path)
        forged.pop('part_sha256')
        forged['fit']['chi2'] += 1.
        task.write(path, task.seal(forged, 'part_sha256'))
        with self.assertRaisesRegex(ValueError, 'previous round'):
            controller.status(self.root)
        path.write_bytes(original)
        ready = controller.local(self.root, state['status_sha256'], 10)
        with patch.object(controller.runner, 'run', side_effect=AssertionError('replay dispatch')):
            final = controller.advance(self.root, ready['status_sha256'])
            self.assertTrue(final['published'])
            self.assertEqual(final['completed_callbacks'], 6)
            self.assertEqual(final, controller.advance(self.root, final['status_sha256']))
            self.assertEqual(len(sweep.build(self.root, [1.,4.])['delta_chi2']), 9)
            result = regions.build(self.root)
        serial = regions.execute(self.parent, self.path/'serial', .01, 3, 6,
                                 spec['plan_sha256'], cutoffs=spec['cutoffs'])
        self.assertEqual(task.canonical(serial), task.canonical(result))

    def test_concurrent_joint_script_tampering_and_publication(self):
        spec = self.plan(joint=True)
        start = controller.prepare(spec, self.root, spec['plan_sha256'])
        token = start['array']['array_sha256']
        script = controller.script(self.root, start['status_sha256'], 2)
        self.assertIn('--array=0-4%2', script)
        self.assertIn('--cpus-per-task=2', script)

        def launch(index):
            args = [sys.executable, controller.__file__, 'worker','--root',str(self.root),
                    '--expected-array-sha256',token]
            if os.name == 'posix':
                args = ['/bin/sh','-c',script]
            out = subprocess.check_output(args, env=dict(os.environ, SLURM_ARRAY_TASK_ID=str(index)))
            return json.loads(out)['index']

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(launch, [3,0])), [3,0])
        state = controller.status(self.root)
        self.assertIn('--array=1-2,4%2', controller.script(self.root, state['status_sha256'], 2))
        ready = controller.local(self.root, state['status_sha256'], 3)
        part = controller.array.part_path(self.root, 3)
        original = part.read_bytes()
        forged = task.read(part)
        forged.pop('part_sha256')
        forged['fit']['trials'][0]['chi2'] += 1.
        task.write(part, task.seal(forged, 'part_sha256'))
        with self.assertRaisesRegex(ValueError,'point replay mismatch'):
            controller.advance(self.root, controller.status(self.root)['status_sha256'])
        self.assertFalse((self.root/'regions.json').exists())
        part.write_bytes(original)
        raw = next(self.root.glob('evaluations/*/attempt-*/responses.json'))
        saved = raw.read_bytes()
        raw.write_text('{"responses":[0,0]}')
        with self.assertRaisesRegex(ValueError, 'evidence mismatch'):
            controller.advance(self.root, ready['status_sha256'])
        raw.write_bytes(saved)
        self.assertTrue(controller.advance(self.root, ready['status_sha256'])['published'])
        self.assertEqual(regions.build(self.root)['region']['new_points'], 5)

    def test_approval_locks_attempts_and_runtime_drift(self):
        spec = self.plan()
        with self.assertRaisesRegex(ValueError, 'approval'):
            controller.prepare(spec, self.root, '0'*64)
        self.assertFalse(self.root.exists())
        start = controller.prepare(spec, self.root, spec['plan_sha256'])
        token = start['array']['array_sha256']
        with self.assertRaisesRegex(ValueError, 'invalid slot'):
            controller.worker(self.root, -1, token)
        directory = self.root/'slots'/'0'
        directory.mkdir()
        with task.controller(directory):
            state = controller.status(self.root)
            self.assertEqual(state['locked'], [0])
            with self.assertRaisesRegex(ValueError,'no dispatchable'):
                controller.script(self.root, state['status_sha256'], 1)
            with self.assertRaisesRegex(RuntimeError,'locked'):
                controller.worker(self.root, 0, token)
        controller.worker(self.root, 0, token)
        controller.array.part_path(self.root, 0).unlink()
        with patch.object(controller.runner,'run',side_effect=AssertionError('cached fit dispatched')):
            controller.worker(self.root, 0, token)
        controller.array.part_path(self.root, 0).unlink()
        next(self.root.glob('evaluations/*/success.json')).unlink()
        with self.assertRaisesRegex(ValueError, 'unresolved attempt'):
            controller.worker(self.root, 0, token)
        self.model.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            controller.status(self.root)


if __name__ == '__main__':
    unittest.main()
