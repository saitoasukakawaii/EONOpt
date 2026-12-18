"""Budgeted sampling of multiple thresholds on one physical grid."""
import itertools
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import inverse_task as task
import profile_contours as contours
import profile_likelihood as profile
import profile_multilevel as multi
import profile_regions as regions
import profile_report as report
import profile_sweep as sweep
import gui_view as gui
import test_inverse_task_integration as fixture


def grid(axes, value):
    points = []
    for xy in itertools.product(*axes):
        d = value(*xy)
        points.append(dict(coordinates=list(xy), delta_chi2=d,
                           inside=None if d is None else d <= .5))
    return dict(points=points, baseline=dict(chi2=0.), cutoff=.5)


def propose(base, widths, cutoffs, cap):
    samples = {tuple(p['coordinates']): p for p in base['points']}
    return multi.propose(samples, widths, cutoffs, cap)[1]


class MultiLevel(unittest.TestCase):
    def test_joint_candidates_match_union_of_independent_grids(self):
        rng = random.Random(170)
        cutoffs = [.25, .5, .75]
        for _ in range(50):
            axes = [sorted(rng.sample(range(30), rng.randint(2,9))) for _ in range(2)]
            widths = [rng.uniform(.1,8), rng.uniform(.1,8)]
            samples = {xy: dict(delta_chi2=rng.choice([*cutoffs, None, rng.random()]))
                       for xy in itertools.product(*axes)}
            expected = [set(), set()]
            for cutoff in cutoffs:
                mask = {xy: dict(inside=None if p['delta_chi2'] is None else p['delta_chi2'] <= cutoff)
                        for xy, p in samples.items()}
                independent = contours.propose(mask, widths)[0]
                for axis, candidates in zip(expected, independent):
                    axis.update(candidates)
            cost = math.prod(map(len, expected)) - len(samples)
            for cap in (cost, cost//2):
                grid_axes, step = multi.propose(samples, widths, cutoffs, cap)
                self.assertEqual(step['full_round_points'], cost)
                self.assertEqual(math.prod(step['shape']) - len(samples), step['new_points'])
                self.assertLessEqual(step['new_points'], cap)
                self.assertTrue(all(set(a) <= e for a,e in zip(grid_axes, expected)))
                if cap == cost:
                    self.assertEqual(list(map(set, grid_axes)), expected)

    def test_shared_brackets_recomputed_after_each_round(self):
        base = grid([[0., 1.]], lambda x: x)
        spec = dict(widths=[.25], cutoffs=[.25,.75], rounds=3, point_limit=3)
        calls = []

        def solve(xy):
            calls.append(xy)
            return dict(chi2=xy[0], resolved=True)

        def geometry(b):
            return regions.refine(b, .25, 0, None)

        result = multi.refine(base, spec, solve, geometry)
        self.assertEqual(calls, [(.5,),(.25,),(.75,)])
        self.assertEqual(result['stop_reason'], 'width_reached')
        self.assertEqual(result['brackets'][0]['status'], 'not_targeted')
        self.assertEqual([r['new_points'] for r in result['rounds']], [1,2])
        self.assertEqual([t['wide_cells'] for t in result['targets']], [0,0])
        self.assertEqual([t['mixed_cells'] for t in result['targets']], [1,1])
        self.assertEqual([p['coordinates'] for p in base['points']], [[0.],[1.]])
        with self.assertRaisesRegex(ValueError, 'improves baseline'):
            multi.refine(base, spec, lambda xy: dict(chi2=-1., resolved=True), geometry)

    def test_priorities_and_missing_cells(self):
        base = grid([[0,1,2,3]], lambda x: [0,1,4,None][x])
        step = propose(base, [.1], [.5,1.,2.,3.,5.], 1)
        self.assertEqual(step['splits'], [[1.5]])
        self.assertEqual(step['incomplete_cells'], 1)
        self.assertEqual(step['full_round_points'], 2)
        self.assertEqual([t['mixed_cells'] for t in step['targets']], [1,1,1,1,0])
        base = grid([[0,1],[0,1]], lambda x,y: x if y else None)
        step = propose(base, [.1,.1], [.5], 10)
        self.assertEqual(step['new_points'], 0)
        self.assertEqual(step['incomplete_cells'], 1)

    def test_line_cost_includes_intersections(self):
        base = grid([[0.,1.],[0.,1.]], lambda x,y: x+y)
        controls = dict(widths=[.2,.1], cutoffs=[.2,.5,1.5], rounds=1)
        step = propose(base, controls['widths'], controls['cutoffs'], 4)
        self.assertEqual(step['new_points'], 2)
        self.assertEqual(step['full_round_points'], 5)
        self.assertEqual(step['splits'], [[],[.5]])
        for budget in range(2, 7):
            calls = []

            def solve(xy):
                calls.append(xy)
                return dict(chi2=sum(xy), resolved=True)

            region = multi.refine(base, dict(controls, point_limit=budget), solve, regions.joint)
            expected = 2 if budget < 5 else 5
            self.assertEqual(len(set(calls)), expected)
            self.assertEqual(len(calls), expected)
            self.assertEqual(math.prod(map(len, region['axes'])), 4+expected)
            self.assertEqual(region['new_points'], expected)
            self.assertEqual(region['rounds'][0]['new_points'], expected)

    def test_round_precision_and_unresolved_stops(self):
        base = grid([[0,1],[0,1]], lambda x,y: x)
        spec = dict(widths=[.1,.1], cutoffs=[.5], point_limit=12, rounds=1)
        result = multi.refine(base, spec, lambda xy: dict(chi2=xy[0], resolved=True), regions.joint)
        self.assertEqual(result['stop_reason'], 'round_limit')
        result = multi.refine(base, spec, lambda xy: dict(chi2=1., resolved=False), regions.joint)
        self.assertEqual(result['stop_reason'], 'no_resolved_crossing')
        self.assertEqual(result['unresolved_cells'], 4)
        self.assertEqual(result['paths'], [])
        tight = grid([[1.,math.nextafter(1.,2.)],[0.,1.]], lambda x,y: float(x > 1.))
        result = multi.refine(tight, dict(spec, widths=[1e-20,1.]), None, regions.joint)
        self.assertEqual(result['stop_reason'], 'precision_limit')
        self.assertEqual(result['targets'][0]['wide_cells'], 1)

    def test_cli_approval_receipts_sweep_and_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            problem, _ = fixture.TaskIntegration().fixture(path)
            parent, child = path/'original', path/'refined'
            request = dict(schema=profile.REQUEST, axes={'x':[1.,1.4,1.8]},
                           starts=[[1.4]], cutoff=4., max_model_callbacks=43)
            plan = profile.preview(problem, request)[0]
            profile.execute(problem, request, parent, plan['plan_sha256'])
            original = (parent/'profile.json').read_bytes()
            cli = [sys.executable, regions.__file__]
            args = ['--parent', str(parent), '--cutoffs', '1', '4', '25',
                    '--max-model-callbacks','4','--rounds','3','--tolerance','.01']
            spec = json.loads(subprocess.check_output(cli+['preview']+args))
            self.assertEqual(spec['first_round']['new_points'], 2)
            self.assertEqual(spec['callback_upper_bound'], 4)
            with self.assertRaisesRegex(ValueError, 'approval'):
                regions.execute(parent, child, .01, 3, 4, spec['plan_sha256'], cutoffs=[1,4])
            self.assertFalse(child.exists())
            result = json.loads(subprocess.check_output(cli+['run']+args+[
                '--root',str(child),'--expected-plan-sha256',spec['plan_sha256']]))
            self.assertEqual(result['model_callbacks'], 4)
            self.assertEqual(result['region']['stop_reason'], 'point_limit')
            self.assertEqual(result['region']['rounds'][0], spec['first_round'])
            self.assertEqual((parent/'profile.json').read_bytes(), original)
            with patch.object(profile.runner,'run',side_effect=AssertionError('solver dispatch')):
                data = sweep.build(child, [1.,4.,16.,25.])
                self.assertEqual(len(data['delta_chi2']), 7)
                self.assertIsNone(data['levels'][2]['refinement_target'])
                self.assertEqual(data['levels'][1]['refinement_target'], result['region']['targets'][1])
                html = report.render(gui.envelope('profile-sweep', data))
                self.assertIn(b'This cutoff was not targeted', html)
                self.assertIn(b'4 new points', html)
                # Allow pre-stability receipt replay without reviving old execution approvals.
                legacy = dict(spec)
                legacy.pop('plan_sha256')
                legacy['implementation_sha256'] = '9d60555641101ee371afd690a41de66b48c396a1ae6d00439813e8631c9009fa'
                legacy['multilevel_sha256'] = '9c80c929d86326d592cb47e4cf66dd7446a7cab3679365a7d8665e1562ad63f0'
                legacy = task.seal(legacy, 'plan_sha256')
                task.write(child/'refinement.json', legacy)
                result['refinement'] = legacy
                result.pop('view_sha256')
                task.write(child/'regions.json', task.seal(result, 'view_sha256'))
                self.assertEqual(regions.build(child)['refinement'], legacy)
                with self.assertRaisesRegex(ValueError, 'approval'):
                    regions.execute(parent, path/'legacy', .01, 3, 4, legacy['plan_sha256'],
                                    cutoffs=legacy['cutoffs'])
                result['region']['targets'][0]['mixed_cells'] += 1
                task.write(child/'regions.json', task.seal(result, 'view_sha256'))
                with self.assertRaisesRegex(ValueError, 'region replay mismatch'):
                    regions.build(child)


if __name__ == '__main__':
    unittest.main()
