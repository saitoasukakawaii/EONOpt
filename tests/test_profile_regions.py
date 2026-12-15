import json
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
                self.assertEqual(len(regions.build(parent)['region']['brackets']), 2)
                raw = next(child.glob('evaluations/*/attempt-*/responses.json'))
                raw.write_text('{"responses":[80]}')
                with self.assertRaisesRegex(ValueError, 'evidence mismatch'):
                    regions.build(child)


if __name__ == '__main__':
    unittest.main()
