"""Local identifiability, sensitivity-adapted grids and verified request handoff."""
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import gui_view as gui
import inverse_task as task
import profile_design as design
import profile_likelihood as profile
import profile_sweep as sweep
import test_inverse_task_integration as inverse


def params(n):
    return [dict(name=k, lower=0., upper=1., recovered=.5, bound='interior')
            for k in 'xyzw'[:n]]


class Design(unittest.TestCase):
    def test_signal_restored_by_fixing_negative_partner(self):
        # z is well measured and independent. The data distinguish only 2x-y.
        data = design.diagnose(params(3), [[2,0], [-1,0], [0,3]], 1e-8)
        self.assertEqual(data['data_rank'], 2)
        self.assertEqual(data['nullity'], 1)
        self.assertEqual(data['axis_order'], ['x','y'])
        self.assertEqual(data['axis_norms'], [2.,1.])
        self.assertAlmostEqual(data['axis_cosine'], -1.)
        self.assertEqual([p['conditional_norm'] for p in data['parameters']], [0.,0.,3.])
        self.assertEqual([p['status'] for p in data['parameters']],
                         ['compensated','compensated','independent'])

    def test_joint_dependence_without_parallel_pairs(self):
        cols = [[1.,0.], [0.,1.], [1.,1.]]
        data = design.diagnose(params(3), cols, 1e-8, ['y','x'])
        self.assertEqual(data['axis_order'], ['x','y'])
        self.assertEqual(data['nullity'], 1)
        self.assertTrue(all(p['status'] == 'compensated' for p in data['parameters']))
        self.assertAlmostEqual(data['axis_cosine'], -1.)
        self.assertAlmostEqual(data['axis_norms'][0], math.sqrt(.5))

    def test_physical_rescaling_and_partial_projection(self):
        p = params(2)
        data = design.diagnose(p, [[3.,4.,0.], [0.,1.,0.]], 1e-8, ['x'])
        self.assertAlmostEqual(data['parameters'][0]['conditional_norm'], 3.)
        self.assertAlmostEqual(data['parameters'][1]['conditional_norm'], .6)
        p[0].update(upper=1000., recovered=500.)
        scaled = design.diagnose(p, [[.003,.004,0.], [0.,1.,0.]], 1e-8, ['x'])
        self.assertEqual(data, scaled)
        request = design.design(p, scaled, {'budget':10}, 2, .09, 120, 5)
        self.assertEqual(request['starts'], [[500.,.5]])
        self.assertEqual(request['axes']['x'], [0.,400.,500.,600.,1000.])
        with self.assertRaisesRegex(ValueError, 'at least 80'):
            design.design(p, scaled, {'budget':10}, 2, .09, 79, 5)

    def test_rank_threshold_and_inactive_axes(self):
        data = design.diagnose(params(3), [[1,0], [1,1e-10], [0,0]], 1e-8)
        self.assertEqual(data['data_rank'], 1)
        self.assertEqual(data['parameters'][2]['status'], 'weak_column')
        data = design.diagnose(params(2), [[0,0],[0,0]], 1e-8)
        self.assertEqual(data['data_rank'], 0)
        self.assertIsNone(data['axis_cosine'])
        p = params(2)
        p[0].update(recovered=0., bound='lower')
        zero = design.diagnose(p, [[0],[0]], 1e-8)
        req = design.design(p, zero, {'budget':10}, 1, 1., 22, 5)
        self.assertEqual(req['axes']['x'], [0.,.25,.5,1.])
        self.assertEqual(req['axes']['y'], [0.,.5,1.])
        self.assertEqual(zero['parameters'][0]['bound'], 'lower')

    def test_limits_and_unsupported_inputs(self):
        for axes in ([], ['x','x'], ['z'], ['y','x','z'], 'x', [1]):
            with self.subTest(axes=axes), self.assertRaises(ValueError):
                design.diagnose(params(2), [[1],[0]], 1e-8, axes)
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            design.diagnose(params(1), [[math.inf]], 1e-8)
        with patch.object(design.workbench, 'build') as build:
            for controls in ((False, 10, 3), (math.nan, 10, 3), (0, 10, 5),
                             (1, True, 5), (1, 1000001, 5), (1, 100, 65)):
                with self.assertRaises(ValueError):
                    design.build('.', *controls[:2], axis_points=controls[2])
            build.assert_not_called()
            build.return_value = dict(completion=dict(stationary=False))
            with self.assertRaisesRegex(ValueError, 'stationary'):
                design.build('.', 1, 100)

    def test_audited_design_to_sweep(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            problem, model = inverse.TaskIntegration().fixture(root)
            model.write_text("import json\np=json.load(open('parameters.json'))\n"
                             "json.dump({'responses':[p['x']+p['y']]},open('responses.json','w'))\n",
                             encoding='utf8')
            config = task.read(problem)
            config['parameters'].append(dict(config['parameters'][0], name='y'))
            for e in config['experiments']:
                spec = root/e['spec']
                task.write(spec, dict(task.read(spec), parameters=['x','y']))
                e['observed'] = [2. if e['role']=='train' else 3.]
            task.write(problem, config)
            job = root/'job'
            task.prepare(problem, job)
            task.run(job)

            request, view = root/'design.json', root/'view.json'
            output = root/'request.json'
            evidence = dict(root='job', cutoff=1., max_model_callbacks=65)
            task.write(request, dict(schema=gui.REQUEST, kind='profile-design', evidence=evidence))
            with patch.object(profile.runner, 'run', side_effect=AssertionError('model dispatch')):
                envelope = gui.build(request, view)
                gui.publish(view, envelope)
                plan_hash = design.export(request, view, output)
                with self.assertRaises(FileExistsError):
                    design.export(request, view, output)
                with self.assertRaisesRegex(ValueError, 'aliases evidence'):
                    design.export(request, view, job/'request.json')
                result = envelope['payload']
                self.assertEqual(result['diagnosis']['data_rank'], 1)
                self.assertAlmostEqual(result['diagnosis']['axis_cosine'], 1.)
                self.assertAlmostEqual(result['request']['axes']['x'][1], .9)
                self.assertEqual(result['callback_upper_bound'], 65)
                plan, _ = profile.preview(problem, task.read(output))
                self.assertEqual(plan_hash, plan['plan_sha256'])
                result['request']['axes']['x'][1] = .8
                result.pop('view_sha256')
                task.write(view, gui.envelope('profile-design', task.seal(result,'view_sha256')))
                with self.assertRaisesRegex(ValueError, 'recomputed'):
                    design.export(request, view, root/'forged.json')
                self.assertFalse((root/'forged.json').exists())

            run = root/'profile'
            profile.execute(problem, task.read(output), run, plan_hash)
            data = sweep.build(run, [1., 4.])
            self.assertEqual(len(data['delta_chi2']), 25)
            self.assertTrue(data['levels'][0]['inside_count'] > 0)
            self.assertGreater(data['levels'][1]['inside_count'], data['levels'][0]['inside_count'])
            raw = next((job/'run').glob('evaluations/*/attempt-*/responses.json'))
            raw.write_text('{"responses":[-20]}')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                gui.build(request, view)


if __name__ == '__main__':
    unittest.main()
