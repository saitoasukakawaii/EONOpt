import concurrent.futures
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
import profile_array as array
import profile_likelihood as profile
import test_inverse_task_integration as fixture


class Array(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='profile array ')
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name).resolve()
        self.root = self.path/'array job'
        self.problem, self.model = fixture.TaskIntegration().fixture(self.path)
        self.req = dict(schema=profile.REQUEST, starts=[[1.4],[1.]],
                        axes={'x':[1.,1.4,1.8]}, cutoff=4., max_model_callbacks=83)
        self.approval = profile.preview(self.problem, self.req)[0]['plan_sha256']

    def prepare(self):
        state = array.prepare(self.problem, self.req, self.root, self.approval)
        self.token = state['array']['array_sha256']
        return state

    def test_concurrent_cli_resume_and_exact_replay(self):
        first = self.prepare()
        self.assertEqual(first['pending'], list(range(5)))
        script = array.script(self.root, first['status_sha256'], 2)
        self.assertIn('--array=0-4%2', script)
        self.assertIn('#SBATCH --cpus-per-task=1', script)
        self.assertFalse((self.root/'evaluations').exists())

        def launch(index):
            cmd = [sys.executable, array.__file__, 'worker', '--root', str(self.root),
                   '--expected-array-sha256', self.token]
            if os.name == 'posix':
                cmd = ['/bin/sh', '-c', script]
            data = subprocess.check_output(cmd, env=dict(os.environ, SLURM_ARRAY_TASK_ID=str(index)))
            return json.loads(data)['index']

        # Index 0 and index 3 both evaluate x=1.4. No duplicate attempt is permitted.
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(launch, [3,0])), [3,0])
        partial = array.status(self.root)
        self.assertEqual(partial['pending'], [1,2,4])
        with self.assertRaisesRegex(ValueError, 'stale'):
            array.script(self.root, first['status_sha256'], 2)
        self.assertIn('--array=1-2,4%2', array.script(self.root, partial['status_sha256'], 2))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            array.finalize(self.root, partial['status_sha256'])
        with patch.object(array.runner, 'run', side_effect=AssertionError('duplicate dispatch')):
            self.assertEqual(array.worker(self.root, 3, self.token)['index'], 3)
        for index in [4,2,1]:
            array.worker(self.root, index, self.token)
        final = array.status(self.root)
        with patch.object(array.runner, 'run', side_effect=AssertionError('unexpected dispatch')):
            digest = array.finalize(self.root, final['status_sha256'])
            result = profile.build(self.root)
            self.assertEqual(result['view_sha256'], digest)
            self.assertEqual(result['model_callbacks'], final['completed_callbacks'])
            self.assertEqual(result['unique_requests'], len(list(self.root.glob('evaluations/*/attempt-*'))))
            self.assertAlmostEqual(result['points'][0]['delta_chi2'], 64.)
            self.assertEqual([pt['inside'] for pt in result['points']], [False,True,False])
            self.assertEqual(digest, array.finalize(self.root, array.status(self.root)['status_sha256']))
        self.assertTrue(array.status(self.root)['published'])

    def test_multistart_per_coordinate_and_forged_checkpoint(self):
        problem = task.read(self.problem)
        problem['parameters'].append(dict(problem['parameters'][0], name='y'))
        self.model.write_text("import json\np=json.load(open('parameters.json'))\n"
                              "json.dump({'responses':[p['x']+p['y'],p['y']]},open('responses.json','w'))\n")
        for e in problem['experiments']:
            path = self.path/e['spec']
            task.write(path, dict(task.read(path), parameters=['x','y'], responses=['sum','y']))
            e.update(observed=[2.8,1.4], sigma=[1.,1.])
        task.write(self.problem, problem)
        self.req.update(starts=[[1.4,1.4],[1.,1.]], axes={'x':[1.,1.8]}, max_model_callbacks=240)
        self.approval = profile.preview(self.problem, self.req)[0]['plan_sha256']
        self.assertEqual(self.prepare()['array']['count'], 6)
        for i in reversed(range(6)):
            part = array.worker(self.root, i, self.token)
            self.assertEqual((part['unit'], part['start']), divmod(i,2))
        path = array.part_path(self.root, 2)
        original = path.read_bytes()
        forged = task.read(path)
        forged['trial']['chi2'] += 1.
        forged.pop('part_sha256')
        task.write(path, task.seal(forged, 'part_sha256'))
        with self.assertRaisesRegex(ValueError, 'trial replay mismatch'):
            array.finalize(self.root, array.status(self.root)['status_sha256'])
        self.assertFalse((self.root/'profile.json').exists())
        path.write_bytes(original)
        array.finalize(self.root, array.status(self.root)['status_sha256'])
        for pt in profile.build(self.root)['points']:
            self.assertAlmostEqual(pt['delta_chi2'], .08, places=6)

    def test_lock_approval_and_failed_attempt(self):
        with self.assertRaisesRegex(ValueError,'approval'):
            array.prepare(self.problem, self.req, self.root, '0'*64)
        self.assertFalse(self.root.exists())
        self.prepare()
        with self.assertRaisesRegex(ValueError,'stale'):
            array.worker(self.root, 0, '0'*64)
        with self.assertRaisesRegex(ValueError,'index'):
            array.worker(self.root, -1, self.token)
        directory = self.root/'slots'/'0'
        directory.mkdir()
        with task.controller(directory):
            self.assertEqual(array.status(self.root)['locked'], [0])
            with self.assertRaisesRegex(RuntimeError,'locked'):
                array.worker(self.root, 0, self.token)
        with array.claim(self.root, 'busy', 0):
            with self.assertRaisesRegex(RuntimeError,'busy'):
                with array.claim(self.root, 'busy', 0):
                    self.fail('lock stolen')
        array.worker(self.root, 3, self.token)
        next(self.root.glob('evaluations/*/success.json')).unlink()
        with self.assertRaisesRegex(ValueError,'unresolved'):
            array.worker(self.root, 0, self.token)
        self.model.write_text('changed')
        with self.assertRaisesRegex(ValueError,'inputs changed'):
            array.status(self.root)


if __name__ == '__main__':
    unittest.main()
