import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import gui_view as gui
import profile_likelihood as profile
import profile_batches as batches
import test_inverse_task_integration as fixture


def problem(n, budget=100):
    return dict(names=list('xyz'[:n]), lower=[-2.]*n, upper=[2.]*n,
                options=dict(budget=budget, iterations=40, fd_step=1e-5, gradient_tolerance=1e-7))


class Profiles(unittest.TestCase):
    def test_nuisance_refit(self):
        p = problem(2)
        result = profile.analyze(p, {'x': [-1,0,1]}, [[0,0],[1,1]], .49,
                                 lambda x: [x[0]+x[1], x[1]])
        self.assertTrue(result['baseline_valid'])
        self.assertEqual([a['inside'] for a in result['points']], [False, True, False])
        for pt in result['points']:
            x, = pt['coordinates']
            self.assertAlmostEqual(pt['delta_chi2'], .5*x*x)
            self.assertAlmostEqual(pt['trials'][pt['best_index']]['parameters'][1], -.5*x)

    def test_disconnected_nonlinear_profile(self):
        result = profile.analyze(problem(1), {'x': [-2,-1,0,1,2]}, [[0],[1],[-1]], .5,
                                 lambda x: [x[0]**2-1])
        self.assertEqual(result['baseline']['best_index'], 1)
        self.assertEqual([r['first'] for r in result['sampled_components']], [-1,1])
        self.assertEqual([r['last'] for r in result['sampled_components']], [-1,1])
        self.assertTrue(all(len(pt['trials']) == 1 for pt in result['points']))

    def test_joint_ridge_and_free_coordinate(self):
        result = profile.analyze(problem(3), {'y': [-1,0,1], 'x': [-1,0,1]},
                                 [[0,0,0],[1,-1,0]], .01,
                                 lambda x: [x[0]+x[1], x[2]-x[0]])
        self.assertEqual(result['axis_order'], ['x','y'])
        self.assertEqual([pt['coordinates'] for pt in result['points'] if pt['inside']],
                         [[-1,1],[0,0],[1,-1]])
        self.assertIsNone(result['sampled_components'])
        self.assertTrue(all(len(pt['trials']) == 1 for pt in result['points']))

    def test_failed_reference_and_better_grid(self):
        for p in (problem(1, 1), problem(1)):
            result = profile.analyze(p, {'x': [0,1]}, [[0]], 1., lambda x: [x[0]**2-1])
            self.assertTrue(result['better_conditional_fit'])
            self.assertFalse(result['baseline_valid'])
            self.assertTrue(all(pt['inside'] is None for pt in result['points']))

    def test_unresolved_point_breaks_component(self):
        p = problem(2, 5)
        result = profile.analyze(p, {'x': [-1,0,1]}, [[0,0]], 2.,
                                 lambda x: [x[1] - x[0]*(x[0]+1)/2])
        self.assertTrue(result['baseline_valid'])
        self.assertEqual([pt['inside'] for pt in result['points']], [True, True, None])
        self.assertEqual(result['sampled_components'], [
            dict(first=-1, last=0, left='grid_edge', right='unresolved')])

    def test_invalid_layout(self):
        for axes in ({'x':[1,1]}, {'y':[0,1]}, {'x':[-3,0]}, {'x':[0,True]}, {'x':[1,0]}):
            with self.assertRaises(ValueError):
                profile.layout(problem(1), axes, [[0]], 1.)

    def test_batch_interruption_and_receipt_only_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config, _ = fixture.TaskIntegration().fixture(root)
            req = dict(schema=profile.REQUEST, axes={'x':[.8,.9,1.1]},
                       starts=[[1.4]], cutoff=3.84, max_model_callbacks=43)
            job = root/'batch'
            plan, _ = profile.preview(config, req)
            with patch.object(profile.runner, 'run', side_effect=AssertionError('early dispatch')):
                first = batches.prepare(config, req, job, plan['plan_sha256'])
            self.assertEqual(first['total_units'], 4)
            self.assertEqual(first['next_unit']['kind'], 'baseline')
            initial = batches.advance(job, first['status_sha256'], 1)
            self.assertEqual(initial['completed_units'], 1)
            self.assertEqual(initial['next_unit']['fixed'], {'x':.8})
            with self.assertRaisesRegex(ValueError, 'stale'):
                batches.advance(job, first['status_sha256'], 1)
            with profile.task.controller(job):
                with self.assertRaisesRegex(RuntimeError, 'locked'):
                    batches.status(job)
            original = batches.run_unit
            def interrupt(*args):
                if args[3] == 2:
                    raise RuntimeError('interruption')
                return original(*args)
            with patch.object(batches, 'run_unit', side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, 'interruption'):
                    batches.advance(job, initial['status_sha256'], 3)
            current = batches.status(job)
            self.assertEqual(current['completed_units'], 2)
            self.assertFalse((job/'profile.json').exists())
            with patch.object(profile, 'evaluate', side_effect=RuntimeError('verification stopped')):
                with self.assertRaisesRegex(RuntimeError, 'verification stopped'):
                    batches.advance(job, current['status_sha256'], 2)
            pending = batches.status(job)
            self.assertEqual(pending['phase'], 'ready_to_verify')
            with patch.object(profile.runner, 'run', side_effect=AssertionError('unexpected dispatch')):
                done = batches.advance(job, pending['status_sha256'], 1)
                self.assertEqual(done['phase'], 'complete')
                result = profile.build(job)
                self.assertEqual(result['model_callbacks'], done['completed_callbacks'])
                self.assertEqual(result['unique_requests'], len(list(job.glob('evaluations/*/attempt-*'))))
                self.assertEqual(result['points'][0]['coordinates'], [.8])
                with self.assertRaisesRegex(ValueError, 'already complete'):
                    batches.advance(job, done['status_sha256'], 1)

    def test_batch_lost_checkpoint_and_uncertain_attempt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config, _ = fixture.TaskIntegration().fixture(root)
            req = dict(schema=profile.REQUEST, axes={'x':[.8,.9]},
                       starts=[[1.4]], cutoff=3.84, max_model_callbacks=42)
            job = root/'batch'
            plan, _ = profile.preview(config, req)
            initial = batches.prepare(config, req, job, plan['plan_sha256'])
            write = profile.task.write
            target = '00000.json'

            def interrupted(path, value):
                if path.name == target:
                    raise RuntimeError('lost checkpoint')
                write(path, value)
            with patch.object(profile.task, 'write', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'lost checkpoint'):
                    batches.advance(job, initial['status_sha256'], 1)
            with patch.object(subprocess, 'Popen', side_effect=AssertionError('repeated solve')):
                current = batches.advance(job, initial['status_sha256'], 1)
            self.assertEqual(current['completed_units'], 1)
            target = '00001.json'
            with patch.object(profile.task, 'write', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'lost checkpoint'):
                    batches.advance(job, current['status_sha256'], 1)
            for path in job.glob('evaluations/*/success.json'):
                path.unlink()
            with self.assertRaisesRegex(ValueError, 'unfinished or failed'):
                batches.advance(job, current['status_sha256'], 1)
            part = job/'parts'/'00000.json'
            bad = profile.task.read(part)
            bad['callbacks'] += 1
            write(part, bad)
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                batches.status(job)

    def test_cli_approval_and_zero_dispatch_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config, _ = fixture.TaskIntegration().fixture(root)
            req = dict(schema=profile.REQUEST, axes={'x':[1.,1.4,1.5]},
                       starts=[[1.],[1.4]], cutoff=3.84, max_model_callbacks=83)
            with self.assertRaisesRegex(ValueError, 'budget'):
                profile.preview(config, dict(req, max_model_callbacks=82))
            job = root/'profile'
            request = root/'request.json'
            profile.task.write(request, req)
            cli = [sys.executable, profile.__file__]
            args = ['--problem',str(config),'--request',str(request)]
            plan = json.loads(subprocess.check_output(cli+['preview']+args))
            self.assertEqual(plan['callback_upper_bound'], 83)
            with self.assertRaisesRegex(ValueError,'approval'):
                profile.execute(config, req, job, '0'*64)
            self.assertFalse(job.exists())
            result = json.loads(subprocess.check_output(cli+['run']+args+[
                '--root',str(job),'--expected-plan-sha256',plan['plan_sha256']]))
            self.assertAlmostEqual(result['baseline']['chi2'], 0.)
            for pt, expected in zip(result['points'], [64.,0.,4.]):
                self.assertAlmostEqual(pt['delta_chi2'], expected)
            self.assertEqual(result['model_callbacks'], sum(
                trial['evaluations'] for trial in result['baseline']['trials']) + 3)
            for path in job.glob('evaluations/*/attempt-*/request.json'):
                self.assertEqual(profile.task.read(path)['identity']['configuration_id'],'train')
            with self.assertRaises(FileExistsError):
                profile.execute(config, req, job, plan['plan_sha256'])
            gui_request = root/'gui.json'
            profile.task.write(gui_request, dict(schema=gui.REQUEST,kind='profile-likelihood',
                                                  evidence={'root':'profile'}))
            with patch.object(profile.runner, 'run', side_effect=AssertionError('model replay')):
                self.assertEqual(gui.build(gui_request,root/'output.json')['payload'],result)
                result['points'][0]['inside'] = True
                result.pop('view_sha256')
                profile.task.write(job/'profile.json', profile.task.seal(result, 'view_sha256'))
                with self.assertRaisesRegex(ValueError,'replay mismatch'):
                    profile.build(job)
                raw = next(job.glob('evaluations/*/attempt-*/responses.json'))
                raw.write_text('{"responses":[99]}')
                with self.assertRaisesRegex(ValueError,'evidence mismatch'):
                    profile.build(job)


if __name__ == '__main__':
    unittest.main()
