import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import gui_view as gui
import inverse_task as task
import profile_likelihood as profile
import profile_regions as regions
import profile_contours as contours
import profile_sweep as sweep
import test_profile_likelihood as fixtures
import test_inverse_task_integration as inverse_fixture


class Regions(unittest.TestCase):
    def test_refit_nuisance_and_bisection(self):
        p = fixtures.problem(2)
        def residual(x):
            return [x[0]+x[1], x[1]]
        base = profile.analyze(p, {'x':[-2,0,2]}, [[0,0]], .32, residual)
        def solve(x):
            return profile.fit(p, residual, {0:x}, [1], [[0]])
        result = regions.refine(base, .001, 16, solve)
        self.assertEqual(len(result['brackets']), 2)
        for bracket, target in zip(result['brackets'], [-.8, .8]):
            self.assertTrue(bracket['lower'] <= target <= bracket['upper'])
            self.assertLessEqual(bracket['width'], .001)
            self.assertEqual(bracket['status'], 'tolerance')
        self.assertEqual(len(result['components']), 1)
        self.assertEqual(result['rounds'][0], [-1., 1.])

    def test_disconnected_and_unresolved(self):
        p = fixtures.problem(1)
        def residual(x):
            return [x[0]**2-1]
        base = profile.analyze(p, {'x':[-2,-1,0,1,2]}, [[1]], .25, residual)
        def solve(x):
            return profile.fit(p, residual, {0:x}, [], [[]])
        result = regions.refine(base, .0001, 3, solve)
        self.assertEqual(len(result['components']), 2)
        self.assertEqual(len(result['brackets']), 4)
        self.assertTrue(all(b['status'] == 'round_limit' for b in result['brackets']))
        missing = regions.refine(base, .01, 10, lambda x: dict(solve(x), resolved=False))
        self.assertEqual(missing['brackets'], [])
        self.assertEqual(len(missing['unresolved']), 4)
        self.assertEqual(len(missing['rounds']), 1)
        with self.assertRaisesRegex(ValueError, 'improves baseline'):
            regions.refine(dict(base, baseline={'chi2':2.}), .01, 1, solve)

    def test_joint_closed_diamond(self):
        p = fixtures.problem(2)
        base = profile.analyze(p, {'y':[-1,0,1], 'x':[-1,0,1]}, [[0,0]], .5, lambda x:x)
        result = regions.joint(base)
        self.assertEqual(result['components'], [dict(indices=[[1,1]], touches_grid_edge=False)])
        self.assertEqual(len(result['segments']), 4)
        ends = [tuple(v) for segment in result['segments'] for v in segment]
        for vertex in ((-.5,0.), (.5,0.), (0.,.5), (0.,-.5)):
            self.assertEqual(ends.count(vertex), 2)
        base['points'][4]['inside'] = None
        result = regions.joint(base)
        self.assertEqual(len(result['incomplete_cells']), 4)
        self.assertEqual(result['segments'], [])

    def test_joint_shared_threshold_edge(self):
        base = profile.analyze(fixtures.problem(2), {'x':[-1,0,1], 'y':[-1,1]}, [[0,0]],
                               1., lambda x:x)
        result = regions.joint(base)
        self.assertEqual(len(result['segments']), 1)
        self.assertEqual(sorted(result['segments'][0]), [[0.,-1.],[0.,1.]])

    def test_joint_diagonal_is_ambiguous(self):
        base = profile.analyze(fixtures.problem(2), {'x':[-1,1], 'y':[-1,1]}, [[0,0]],
                               .5, lambda x:[x[0]+x[1]])
        result = regions.joint(base)
        self.assertEqual(len(result['components']), 2)
        self.assertTrue(all(c['touches_grid_edge'] for c in result['components']))
        self.assertEqual(result['ambiguous_cells'], [[0,0]])
        self.assertEqual(result['segments'], [])

    def test_adaptive_circle(self):
        p = fixtures.problem(2)
        base = profile.analyze(p, {'x':[-1,0,1], 'y':[-1,0,1]}, [[0,0]], .49, lambda x:x)
        calls = set()

        def solve(xy):
            self.assertNotIn(xy, calls)
            calls.add(xy)
            return profile.fit(p, lambda x:x, dict(enumerate(xy)), [], [[]])

        result = contours.refine(base, [.125,.125], 6, 4096, solve, regions.joint)
        self.assertEqual(result['stop_reason'], 'width_reached')
        self.assertEqual(len(result['paths']), 1)
        path = result['paths'][0]
        self.assertTrue(path['closed'])
        self.assertEqual(path['vertices'][0], path['vertices'][-1])
        self.assertEqual(len(path['vertices']), len(result['segments'])+1)
        self.assertLess(max(abs(math.hypot(x,y)-.7) for x,y in path['vertices']), .004)
        self.assertEqual(len(calls), sum(r['new_points'] for r in result['rounds']))
        self.assertLess(len(calls), 17*17-9)

    def test_budget_and_incomplete_cells(self):
        p = fixtures.problem(2)
        base = profile.analyze(p, {'x':[-1,0,1], 'y':[-1,0,1]}, [[0,0]], .49, lambda x:x)
        def solve(xy):
            return profile.fit(p, lambda x:x, dict(enumerate(xy)), [], [[]])
        result = contours.refine(base, [.1,.1], 5, 16, solve, regions.joint)
        self.assertEqual(result['stop_reason'], 'point_limit')
        self.assertEqual(len(result['added_points']), 16)
        self.assertGreater(result['next_round_points'], 0)
        result = contours.refine(base, [.1,1.], 1, 16, solve, regions.joint)
        self.assertEqual(result['rounds'][0]['shape'], [5,3])
        self.assertEqual(result['stop_reason'], 'round_limit')
        result = contours.refine(base, [.1,.1], 2, 100,
                                 lambda xy: dict(solve(xy), resolved=False), regions.joint)
        self.assertEqual(len(result['incomplete_cells']), 16)
        self.assertEqual(result['paths'], [])
        self.assertEqual(result['stop_reason'], 'no_resolved_crossing')
        with self.assertRaisesRegex(ValueError, 'improves baseline'):
            contours.refine(dict(base, baseline={'chi2':9.}), [.1,.1], 2, 16, solve, regions.joint)

    def test_branch_and_gap_tracing(self):
        traced = contours.trace([[[0,0],[0,1]], [[0,1],[0,2]], [[0,1],[1,1]],
                                 [[1.000000001,1],[2,1]]])
        self.assertEqual(traced['branch_vertices'], [[0,1]])
        self.assertEqual(len(traced['paths']), 4)
        self.assertFalse(any(path['closed'] for path in traced['paths']))

    def test_joint_cli_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, child = root/'original', root/'refined'
            problem, model = inverse_fixture.TaskIntegration().fixture(root)
            config = task.read(problem)
            config['parameters'].append(dict(config['parameters'][0], name='y'))
            model.write_text("import json\np=json.load(open('parameters.json'))\n"
                             "json.dump({'responses':[p['x'],p['y']]},open('responses.json','w'))\n")
            for e in config['experiments']:
                path = root/e['spec']
                task.write(path, dict(task.read(path), parameters=['x','y'], responses=['a','b']))
                e.update(observed=[1.4,1.4], sigma=[.1,.1])
            task.write(problem, config)
            req = dict(schema=profile.REQUEST, axes={'y':[1.4,1.8],'x':[1.4,1.8]},
                       starts=[[1.4,1.4]], cutoff=5., max_model_callbacks=44)
            approval = profile.preview(problem, req)[0]['plan_sha256']
            profile.execute(problem, req, parent, approval)
            original = (parent/'profile.json').read_bytes()
            with self.assertRaisesRegex(ValueError, 'budget'):
                regions.preview(parent, [.1,.1], 2, 4)
            with self.assertRaisesRegex(ValueError, '2 callbacks required'):
                regions.preview(parent, [.1,.1], 2, 1, cutoffs=[1.,5.])
            partial = regions.preview(parent, [.1,.1], 1, 4, cutoffs=[1.,5.])[0]
            self.assertEqual(partial['first_round']['full_round_points'], 5)
            self.assertEqual(partial['callback_upper_bound'], 2)
            cli = [sys.executable, regions.__file__]
            args = ['--parent', str(parent), '--tolerance', '.1', '--y-tolerance', '.1',
                    '--rounds', '2', '--max-model-callbacks', '5']
            plan = json.loads(subprocess.check_output(cli+['preview']+args))
            self.assertEqual(plan['first_round_points'], 5)
            self.assertEqual(plan['axis_order'], ['x','y'])
            with self.assertRaisesRegex(ValueError, 'approval'):
                regions.execute(parent, child, [.05,.1], 2, 5, plan['plan_sha256'])
            self.assertFalse(child.exists())
            result = json.loads(subprocess.check_output(cli+['run']+args+[
                '--root',str(child),'--expected-plan-sha256',plan['plan_sha256']]))
            self.assertEqual(result['model_callbacks'], 5)
            self.assertEqual(result['region']['stop_reason'], 'point_limit')
            self.assertEqual(len(result['region']['paths']), 1)
            self.assertFalse(result['region']['paths'][0]['closed'])
            self.assertEqual((parent/'profile.json').read_bytes(), original)
            with patch.object(profile.runner,'run',side_effect=AssertionError('unexpected model call')):
                self.assertEqual(regions.build(child), result)
                request = root/'sweep.json'
                task.write(request, dict(schema=gui.REQUEST, kind='profile-sweep',
                                         evidence={'root':'refined', 'cutoffs':[1, 5, 40]}))
                with self.assertRaisesRegex(ValueError, 'aliases evidence'):
                    gui.build(request, parent/'out.json')
                data = gui.build(request, root/'view.json')['payload']
                self.assertEqual(data['source']['refinement_sha256'], result['view_sha256'])
                self.assertEqual(len(data['delta_chi2']), 9)
                self.assertEqual(data['levels'][1]['paths'], result['region']['paths'])
                self.assertEqual(data['levels'][2]['inside_count'], 9)
                result['region']['paths'][0]['closed'] = True
                result.pop('view_sha256')
                task.write(child/'regions.json', task.seal(result,'view_sha256'))
                with self.assertRaisesRegex(ValueError, 'region replay mismatch'):
                    regions.build(child)
                with self.assertRaisesRegex(ValueError, 'region replay mismatch'):
                    sweep.build(child, [5])
                # A saved EOPT-167 result may be replayed but never authorize a new run.
                result['region']['paths'][0]['closed'] = False
                plan.pop('plan_sha256')
                plan['implementation_sha256'] = '451d60ff79dfd4c3d63487f1d93ae3ab64d06acf7f1f5780918ba09e823ad70b'
                legacy = task.seal(plan, 'plan_sha256')
                task.write(child/'refinement.json', legacy)
                result['refinement'] = legacy
                task.write(child/'regions.json', task.seal(result, 'view_sha256'))
                self.assertEqual(regions.build(child)['refinement'], legacy)
                with self.assertRaisesRegex(ValueError, 'approval'):
                    regions.execute(parent, root/'legacy-joint', [.1,.1], 2, 5, legacy['plan_sha256'])

    def test_approved_cli_and_no_dispatch_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, child = root/'original', root/'refined'
            problem, _ = inverse_fixture.TaskIntegration().fixture(root)
            request = dict(schema=profile.REQUEST, axes={'x':[1.,1.4,1.8]}, starts=[[1.4]],
                           cutoff=4., max_model_callbacks=43)
            approval = profile.preview(problem, request)[0]['plan_sha256']
            profile.execute(problem, request, parent, approval)
            original = (parent/'profile.json').read_bytes()
            with self.assertRaisesRegex(ValueError, 'budget'):
                regions.preview(parent, .01, 8, 15)
            with self.assertRaisesRegex(ValueError, 'approval'):
                regions.execute(parent, child, .01, 8, 16, '0'*64)
            self.assertFalse(child.exists())
            cli = [sys.executable, regions.__file__]
            args = ['--parent',str(parent),'--tolerance','.01','--rounds','8',
                    '--max-model-callbacks','16']
            spec = json.loads(subprocess.check_output(cli+['preview']+args))
            result = json.loads(subprocess.check_output(cli+['run']+args+[
                '--root',str(child),'--expected-plan-sha256',spec['plan_sha256']]))
            self.assertEqual((parent/'profile.json').read_bytes(), original)
            self.assertLessEqual(result['model_callbacks'], 16)
            self.assertEqual(len(result['region']['brackets']), 2)
            for b, target in zip(result['region']['brackets'], [1.3,1.5]):
                self.assertTrue(b['lower'] <= target <= b['upper'])
                self.assertLessEqual(b['width'], .01)
            req = root/'view-request.json'
            task.write(req, dict(schema=gui.REQUEST, kind='profile-regions', evidence={'root':'refined'}))
            with patch.object(profile.runner,'run',side_effect=AssertionError('unexpected solver')):
                self.assertEqual(gui.build(req,root/'view.json')['payload'], result)
                data = sweep.build(child, [1., 4.])
                self.assertEqual(data['levels'][1]['components'][0]['first'],
                                 result['region']['components'][0]['first'])
                self.assertEqual(data['axes'][0], [p['coordinates'][0] for p in result['region']['points']])
                self.assertEqual(len(regions.build(parent)['region']['brackets']), 2)
                # Legacy EOPT-165 checkpoints remain replayable, never executable approvals.
                spec.pop('plan_sha256')
                spec['implementation_sha256'] = 'ab717d1a4f13369f0f38ecf9a9eb443b746559616244ed404f3746b2da208f3c'
                legacy = task.seal(spec, 'plan_sha256')
                task.write(child/'refinement.json', legacy)
                result['refinement'] = legacy
                result.pop('view_sha256')
                task.write(child/'regions.json', task.seal(result, 'view_sha256'))
                self.assertEqual(regions.build(child)['refinement'], legacy)
                with self.assertRaisesRegex(ValueError, 'approval'):
                    regions.execute(parent, root/'legacy', .01, 8, 16, legacy['plan_sha256'])
                raw = next(child.glob('evaluations/*/attempt-*/responses.json'))
                raw.write_text('{"responses":[80]}')
                with self.assertRaisesRegex(ValueError, 'evidence mismatch'):
                    regions.build(child)


if __name__ == '__main__':
    unittest.main()
