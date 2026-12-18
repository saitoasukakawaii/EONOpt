"""Immutable, independently budgeted continuation of completed profiles."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import gui_view as gui
import inverse_task as task
import profile_likelihood as profile
import profile_refinement_array as array
import profile_regions as regions
import profile_report as report
import profile_sweep as sweep
import test_inverse_task_integration as fixture


class Continuation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='continue profile ')
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name).resolve()
        self.parent = self.path/'parent'
        self.problem, self.model = fixture.TaskIntegration().fixture(self.path)

    def initial(self, joint=False):
        axes, starts = {'x':[1.,1.4,1.8]}, [[1.4]]
        if joint:
            config = task.read(self.problem)
            config['parameters'].append(dict(config['parameters'][0], name='y'))
            self.model.write_text("import json\np=json.load(open('parameters.json'))\n"
                                  "json.dump({'responses':[p['x'],p['y']]},open('responses.json','w'))\n")
            for exp in config['experiments']:
                path = self.path/exp['spec']
                task.write(path, dict(task.read(path), parameters=['x','y'], responses=['a','b']))
                exp.update(observed=[1.4,1.4], sigma=[.1,.1])
            task.write(self.problem, config)
            axes, starts = {'x':[1.4,1.8], 'y':[1.4,1.8]}, [[1.4,1.4]]
        request = dict(schema=profile.REQUEST, axes=axes, starts=starts, cutoff=3.,
                       max_model_callbacks=44)
        plan, _ = profile.preview(self.problem, request)
        profile.execute(self.problem, request, self.parent, plan['plan_sha256'])

    def test_stable_to_width_and_third_stage(self):
        self.initial()
        first, second, third = [self.path/name for name in ('early','continue','final')]
        controls = dict(cutoffs=[3.], stable_shift=.1)
        spec, _ = regions.preview(self.parent, .001, 5, 10, **controls)
        result = regions.execute(self.parent, first, .001, 5, 10, spec['plan_sha256'], **controls)
        self.assertEqual(result['region']['stop_reason'], 'stable_geometry')
        old = (first/'regions.json').read_bytes()
        with patch.object(profile.runner,'run',side_effect=AssertionError('preview dispatch')):
            extra, _ = regions.preview(first, .04, 1, 10)
            self.assertNotIn('stable_shift', extra)
            self.assertEqual(extra['cutoffs'], [3.])
            self.assertEqual(extra['inherited_points'], 7)
            self.assertEqual(extra['prior_refinement_callbacks'], 4)
            self.assertEqual(extra['callback_upper_bound'], 2)
            self.assertEqual(extra['history'][0]['view_sha256'], result['view_sha256'])
            with self.assertRaisesRegex(ValueError, 'approval'):
                regions.execute(first, second, .04, 1, 10, spec['plan_sha256'])
            self.assertFalse(second.exists())
            with self.assertRaisesRegex(ValueError, 'separate'):
                regions.execute(first, self.parent/'nested', .04, 1, 10, extra['plan_sha256'])
        with patch.object(profile.runner, 'run', wraps=profile.runner.run) as run:
            part = regions.execute(first, second, .04, 1, 10, extra['plan_sha256'])
            self.assertEqual(run.call_count, 2)
        self.assertEqual(part['model_callbacks'], 2)
        self.assertEqual(part['region']['stop_reason'], 'round_limit')
        spec, _ = regions.preview(second, .04, 3, 2)
        self.assertEqual(len(spec['history']), 2)
        self.assertEqual(spec['inherited_points'], 9)
        state = array.prepare(spec, third, spec['plan_sha256'])
        state = array.local(third, state['status_sha256'], 1)
        self.assertEqual(state['pending'], [1])
        state = array.local(third, array.status(third)['status_sha256'], 1)
        self.assertTrue(array.advance(third, state['status_sha256'])['published'])
        self.assertEqual(old, (first/'regions.json').read_bytes())
        serial = self.path/'reference'
        plan, _ = regions.preview(self.parent, .04, 5, 8, cutoffs=[3.])
        regions.execute(self.parent, serial, .04, 5, 8, plan['plan_sha256'], cutoffs=[3.])
        with patch.object(profile.runner,'run',side_effect=AssertionError('replay dispatch')):
            data = sweep.build(third, [3.])
            reference = sweep.build(serial, [3.])
            for key in ('axes','delta_chi2','levels'):
                self.assertEqual(data[key], reference[key])
            self.assertEqual(data['refinement']['total_refinement_callbacks'], 8)
            self.assertEqual(data['refinement']['stop_reason'], 'width_reached')
            self.assertIn(b'STAGE 3', report.render(gui.envelope('profile-sweep', data)))
            req = self.path/'view-request.json'
            for kind, fields in [('profile-regions',{}), ('profile-sweep',{'cutoffs':[3.]})]:
                task.write(req,dict(schema=gui.REQUEST,kind=kind,evidence=dict(root='final',**fields)))
                for source in (self.parent, first, second, third):
                    with self.assertRaisesRegex(ValueError,'aliases evidence'):
                        gui.build(req, source/'out.json')
            bad = task.read(first/'regions.json')
            bad.pop('view_sha256')
            bad['model_callbacks'] += 1
            task.write(first/'regions.json', task.seal(bad,'view_sha256'))
            with self.assertRaisesRegex(ValueError, 'prior refinement changed'):
                array.status(third)
            with self.assertRaisesRegex(ValueError, 'region replay mismatch'):
                sweep.build(third, [3.])
            (first/'regions.json').write_bytes(old)
            raw = next(first.glob('evaluations/*/attempt-*/responses.json'))
            raw.write_text('{"responses":[99]}')
            with self.assertRaisesRegex(ValueError,'evidence mismatch'):
                regions.build(third)

    def test_joint_changed_targets_and_sparse_additions(self):
        self.initial(joint=True)
        first, second = self.path/'partial', self.path/'complete'
        widths = [.1,.1]
        spec, _ = regions.preview(self.parent, widths, 1, 2, cutoffs=[3.])
        initial = regions.execute(self.parent, first, widths, 1, 2,
                                  spec['plan_sha256'], cutoffs=[3.])
        self.assertEqual(len(initial['region']['added_points']), 2)
        # Simulate the implementation identity recorded by EOPT-172.
        spec.pop('plan_sha256')
        spec['implementation_sha256'] = '65efefc02b24172b42effe4145e3fafed15a69d62703ccb4a3256ce6b8642690'
        legacy = task.seal(spec, 'plan_sha256')
        task.write(first/'refinement.json', legacy)
        initial.pop('view_sha256')
        initial['refinement'] = legacy
        task.write(first/'regions.json', task.seal(initial,'view_sha256'))
        levels = [1.,3.,10.]
        plan, _ = regions.preview(first, widths, 1, 3, cutoffs=levels)
        self.assertEqual(plan['inherited_points'], 6)
        self.assertEqual(plan['first_round']['new_points'], 3)
        state = array.prepare(plan, second, plan['plan_sha256'])
        self.assertEqual(array.status(second), state)
        finished = array.local(second, state['status_sha256'], 3)
        self.assertTrue(array.advance(second, finished['status_sha256'])['published'])
        current = regions.build(second)
        self.assertEqual(len(current['region']['added_points']), 3)
        data = sweep.build(second, levels)
        self.assertEqual(len(data['delta_chi2']), 9)
        self.assertEqual(data['levels'][1]['paths'], current['region']['paths'])
        self.assertEqual(data['refinement']['total_refinement_callbacks'], 5)
        self.assertEqual(len(list(second.glob('evaluations/*/success.json'))), 3)
        plan.pop('plan_sha256')
        plan['history'][0]['root'] = str(second)
        task.write(second/'refinement.json', task.seal(plan,'plan_sha256'))
        with self.assertRaisesRegex(ValueError,'repeated profile'):
            regions.build(second)


if __name__ == '__main__':
    unittest.main()
