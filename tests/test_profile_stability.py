"""Movement checks for sampled profile geometry and matching array stop decisions."""
import itertools
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import gui_view as gui
import inverse_task as task
import profile_likelihood as profile
import profile_multilevel as multi
import profile_refinement_array as controller
import profile_regions as regions
import profile_report as report
import profile_stability as stability
import profile_sweep as sweep
import test_inverse_task_integration as inverse
from test_profile_multilevel import grid


def compare(axes, fine, fn, cutoff, tolerance=.01, partial=False):
    def sample(coords):
        return {xy: dict(delta_chi2=fn(*xy)) for xy in itertools.product(*coords)}
    step = dict(new_points=1, full_round_points=2 if partial else 1)
    spec = dict(widths=[.01]*len(axes), cutoffs=[cutoff], stable_shift=tolerance)
    return stability.assess(sample(axes), sample(fine), spec, step)['levels'][0]


class Stability(unittest.TestCase):
    def test_normalized_movement_and_rescaling(self):
        for lo, width in [(0.,1.), (-8., 4000.)]:
            result = compare([[lo,lo+width]], [[lo,lo+width/2,lo+width]],
                             lambda x: ((x-lo)/width)**2, .5)
            self.assertEqual(result['status'], 'moving')
            self.assertAlmostEqual(result['max_shift'], 1/6)

    def test_unsafe_comparisons_never_count(self):
        def check(fn, **kwargs):
            return compare([[0,1]], [[0,.5,1]], fn, .5, **kwargs)['status']
        self.assertEqual(check(lambda x: x, partial=True), 'partial_round')
        self.assertEqual(check(lambda x: x), 'threshold_vertex')
        self.assertEqual(check(lambda x: 2.), 'no_crossing')
        self.assertEqual(check(lambda x: None if x==.5 else x), 'unresolved_fit')
        self.assertEqual(check(lambda x: 4*(x-.5)**2), 'crossings_changed')
        for shift in (0, -1, True, math.nan, math.inf, 2):
            with self.assertRaisesRegex(ValueError, 'stable shift'):
                regions.preview('.', .01, 5, 10, cutoffs=[.5], stable_shift=shift)
        with self.assertRaisesRegex(ValueError, 'requires cutoffs'):
            regions.preview('.', .01, 5, 10, stable_shift=.1)

    def test_bending_with_fixed_endpoints_and_topology_guards(self):
        coarse, fine = [[0,1]]*2, [[0,.5,1]]*2
        # Same endpoints at x=.3, with a displacement of .1 on the new middle line.
        result = compare(coarse, fine, lambda x,y: x+.4*y*(1-y), .3)
        self.assertAlmostEqual(result['max_shift'], .1)
        self.assertEqual(result['status'], 'moving')
        self.assertEqual(compare(coarse, fine, lambda x,y: (x-y)**2, .3)['status'], 'ambiguous_cell')
        island = compare(coarse, fine, lambda x,y: (x-.5)**2+(y-.5)**2, .1)
        self.assertEqual(island['status'], 'crossings_changed')
        missing = compare(coarse, fine, lambda x,y: None if x==y==.5 else x, .3)
        self.assertEqual(missing['status'], 'unresolved_fit')

    def test_joint_rounds_reconstruct_from_checkpoints(self):
        base = grid([[0.,1.],[0.,1.]], lambda x,y: x+y)
        spec = dict(widths=[.001,.001], cutoffs=[.3,.7], stable_shift=.001,
                    rounds=6, point_limit=400)
        def solve(xy):
            return dict(chi2=sum(xy), resolved=True)
        result = multi.refine(base, spec, solve, regions.joint)
        self.assertEqual(result['stop_reason'], 'stable_geometry')
        self.assertEqual(len(result['rounds']), 2)
        self.assertGreater(result['stability']['skipped_next_points'], 0)
        samples = {tuple(pt['coordinates']):pt for pt in base['points']}
        parts = []
        for i, step in enumerate(result['rounds']):
            for pt in result['added_points'][len(parts):len(parts)+step['new_points']]:
                samples[tuple(pt['coordinates'])] = pt
                parts.append(dict(coordinates=pt['coordinates'], array_sha256=str(i)))
            self.assertEqual(controller._stable(spec, samples, parts), i==1)
        limited = multi.refine(base, dict(spec, point_limit=3), solve, regions.joint)
        self.assertEqual(limited['stop_reason'], 'point_limit')
        self.assertFalse(limited['rounds'][0]['stability']['stable'])

    def test_all_levels_must_qualify(self):
        base = grid([[0.,1.]], lambda x:x)
        spec = dict(widths=[.01], cutoffs=[.3,1.5], stable_shift=.001, rounds=3, point_limit=20)
        result = multi.refine(base, spec, lambda xy: dict(chi2=xy[0], resolved=True),
                              lambda b: regions.refine(b,.01,0,None))
        self.assertEqual(result['stop_reason'], 'round_limit')
        self.assertEqual(result['stability']['consecutive'], 0)
        self.assertEqual([t['status'] for t in result['stability']['levels']], ['stable','no_crossing'])

    def test_approval_resume_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parent, child = root/'parent', root/'array'
            problem, _ = inverse.TaskIntegration().fixture(root)
            request = dict(schema=profile.REQUEST, axes={'x':[1.,1.4,1.8]},
                           starts=[[1.4]], cutoff=3., max_model_callbacks=43)
            approval = profile.preview(problem, request)[0]['plan_sha256']
            profile.execute(problem, request, parent, approval)
            controls = dict(cutoffs=[3.], stable_shift=.1)
            spec, _ = regions.preview(parent, .001, 5, 10, **controls)
            digest = spec['plan_sha256']
            with self.assertRaisesRegex(ValueError, 'approval'):
                regions.execute(parent, child, .001, 5, 10, digest, cutoffs=[3.], stable_shift=.02)
            self.assertFalse(child.exists())
            state = controller.prepare(spec, child, digest)
            for number in (1,2):
                self.assertEqual(state['array']['round'], number)
                controller.local(child, state['status_sha256'], 2)
                ready = controller.status(child)
                with patch.object(controller.runner,'run',side_effect=AssertionError('dispatch')):
                    state = controller.advance(child, ready['status_sha256'])
                self.assertEqual(state['published'], number==2)
            serial = regions.execute(parent, root/'serial', .001, 5, 10, digest, **controls)
            self.assertEqual(serial['region']['stop_reason'], 'stable_geometry')
            self.assertEqual(serial['model_callbacks'], 4)
            self.assertEqual((child/'regions.json').read_bytes(), (root/'serial/regions.json').read_bytes())
            data = sweep.build(child, [3.,5.])
            html = report.render(gui.envelope('profile-sweep', data))
            self.assertIn(b'Next round skipped', html)
            self.assertIn(b'stable geometry', html)
            serial['region']['stability']['consecutive'] = 0
            serial.pop('view_sha256')
            task.write(child/'regions.json', task.seal(serial, 'view_sha256'))
            with self.assertRaisesRegex(ValueError, 'region replay mismatch'):
                regions.build(child)


if __name__ == '__main__':
    unittest.main()
