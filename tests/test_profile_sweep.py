"""Cutoff comparisons, component histories and audit-only HTML export."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import gui_view as gui
import inverse_task as task
import profile_likelihood as profile
import profile_report as report
import profile_sweep as sweep
import test_inverse_task_integration as inverse
import test_profile_likelihood as fixtures


class Sweep(unittest.TestCase):
    def test_report_limit_stops_rendering_on_first_excess_byte(self):
        def oversized():
            yield 'Δ'
            yield 'xy'
            self.fail('render continued beyond the UTF-8 byte limit')

        with patch.object(gui, 'VIEW_LIMIT', 3):
            with patch.object(report, '_fragments', return_value=iter(['Δ', 'x'])):
                self.assertEqual(report.render({}), 'Δx'.encode())
            with patch.object(report, '_fragments', return_value=oversized()):
                with self.assertRaisesRegex(ValueError, 'byte limit'):
                    report.render({})

    def sampled(self, base, cutoffs):
        source = task.seal(base, 'view_sha256')
        before = task.canonical(source)
        with patch.object(profile, 'build', return_value=source) as replay:
            result = sweep.build(Path(__file__).parent, cutoffs)
            replay.assert_called_once()
        self.assertEqual(task.canonical(source), before)
        return task.verify(result, 'view_sha256')

    def test_wells_merge_at_equality_and_crossings_move(self):
        base = profile.analyze(fixtures.problem(1), {'x': [-2,-1,0,1,2]}, [[1]], .5,
                               lambda x: [x[0]**2-1])
        data = self.sampled(base, [.25, 1, 9])
        a, b, c = data['levels']
        self.assertEqual([v['newly_inside'] for v in data['levels']], [2, 1, 2])
        self.assertEqual(len(a['crossings']), 4)
        self.assertEqual([r['estimate'] for r in a['crossings'][1:3]], [-.75, .75])
        self.assertEqual(b['components'][0]['previous'], [0, 1])
        self.assertEqual(c['components'][0]['previous'], [0])
        self.assertEqual(c['components'][0]['left'], 'grid_edge')
        self.assertEqual(c['crossings'], [])

    def test_no_interpolation_across_missing_fits(self):
        base = profile.analyze(fixtures.problem(1), {'x': [-2,-1,0,1,2]}, [[0]], 1., lambda x: x)
        base['points'][2].update(inside=None, resolved=False, delta_chi2=None)
        data = self.sampled(base, [.25, 1., 4.])
        a, b, c = data['levels']
        self.assertEqual(data['unresolved_count'], 1)
        self.assertFalse(a['components'])
        self.assertEqual([v['estimate'] for v in b['crossings']], [-1., 1.])
        self.assertEqual([v['previous'] for v in c['components']], [[0], [1]])
        self.assertEqual(c['components'][1]['left'], 'unresolved')

    def test_joint_ambiguity_and_merge(self):
        base = profile.analyze(fixtures.problem(2), {'y': [-1,1], 'x': [-1,1]}, [[0,0]],
                               .5, lambda x: [x[0]+x[1]])
        data = self.sampled(base, [.5, 4.])
        a, b = data['levels']
        self.assertEqual(data['axis_order'], ['x','y'])
        self.assertEqual(data['delta_chi2'], [4.,0.,0.,4.])
        self.assertEqual(a['ambiguous_cells'], [[0,0]])
        self.assertEqual(a['paths'], [])
        self.assertEqual(b['components'][0]['previous'], [0,1])
        base['points'][0].update(inside=None, resolved=False, delta_chi2=None)
        data = self.sampled(base, [.5, 4.])
        for level in data['levels']:
            self.assertEqual(level['incomplete_cells'], [[0,0]])
            self.assertFalse(level['paths'])
        html = report.render(gui.envelope('profile-sweep', data))
        self.assertEqual(html.count(b'<rect class="gap"'), 2)

    def test_closed_and_open_paths(self):
        base = profile.analyze(fixtures.problem(2), {'x': [-1,0,1], 'y': [-1,0,1]},
                               [[0,0]], .5, lambda x: x)
        data = self.sampled(base, [.5, 1.5])
        a, b = data['levels']
        self.assertTrue(a['paths'][0]['closed'])
        self.assertEqual(len(b['paths']), 4)
        self.assertTrue(all(not p['closed'] for p in b['paths']))
        self.assertTrue(b['components'][0]['touches_grid_edge'])
        data['axis_order'][0] = '<script>unsafe</script>'
        html = report.render({'payload': data, 'envelope_sha256': '0'*64})
        self.assertNotIn(b'<script>', html)
        self.assertIn(b'&lt;script&gt;', html)
        self.assertEqual(html.count(b'<polyline'), 5)

    def test_invalid_requests_fail_before_replay(self):
        for bad in (None, [], '1', [True], [0], [-1], [1,1.], [2,1], [float('inf')],
                    [float('nan')], [10**320], list(range(1,18))):
            with self.subTest(bad=bad), patch.object(profile,'build') as replay:
                with self.assertRaises(ValueError):
                    sweep.build('.', bad)
                replay.assert_not_called()
        with patch.object(profile, 'build', return_value={'baseline_valid': False}):
            with self.assertRaisesRegex(ValueError, 'baseline'):
                sweep.build('.', [1])

    def test_replay_html_and_rehashed_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            problem, _ = inverse.TaskIntegration().fixture(work)
            root = work/'profile'
            spec = dict(schema=profile.REQUEST, axes={'x':[1.,1.4,1.8]},
                        starts=[[1.4]], cutoff=4., max_model_callbacks=43)
            plan, _ = profile.preview(problem, spec)
            base = profile.execute(problem, spec, root, plan['plan_sha256'])
            req, view, html = work/'request.json', work/'view.json', work/'report.html'
            task.write(req, dict(schema=gui.REQUEST, kind='profile-sweep',
                                 evidence={'root':'profile','cutoffs':[1,4,100]}))
            with patch.object(profile.runner, 'run', side_effect=AssertionError('solver dispatch')):
                envelope = gui.build(req, view)
                data = envelope['payload']
                self.assertEqual(data['source']['profile_sha256'], base['view_sha256'])
                gui.publish(view, envelope)
                self.assertEqual(report.export(req, view, html), envelope['envelope_sha256'])
                self.assertEqual(html.read_bytes().count(b'<section id='), 3)
                self.assertIn(b'id="level1" checked', html.read_bytes())
                with self.assertRaises(FileExistsError):
                    report.export(req, view, html)
                with self.assertRaisesRegex(ValueError, 'aliases evidence'):
                    report.export(req, view, root/'report.html')
                data['levels'][0]['inside_count'] += 1
                data.pop('view_sha256')
                task.write(view, gui.envelope('profile-sweep', task.seal(data, 'view_sha256')))
                with self.assertRaisesRegex(ValueError, 'recomputed'):
                    report.export(req, view, work/'fake.html')
                self.assertFalse((work/'fake.html').exists())
                raw = next(root.glob('evaluations/*/attempt-*/responses.json'))
                raw.write_text('{"responses":[99]}')
                with self.assertRaisesRegex(ValueError, 'evidence mismatch'):
                    gui.build(req, view)


if __name__ == '__main__':
    unittest.main()
