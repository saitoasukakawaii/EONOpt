"""Create a verified double-well profile and an offline cutoff comparison."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import gui_view as gui
import inverse_task as task
import profile_design
import profile_likelihood as profile
import profile_report


def example(root, joint, adaptive=False):
    root = root.resolve()
    root.mkdir(exist_ok=False)
    model = root/'model.py'
    model.write_text("""import json
with open('parameters.json') as f:
    p = json.load(f)
x = p['x']
values = [x*x - 1]
if 'y' in p:
    values.append(p['y'] - x/4)
with open('responses.json', 'w') as f:
    json.dump({'responses': values}, f)
""", encoding='ascii')
    axes = {'x': [i/10 for i in range(-20, 21)]}
    start = [1.]
    if joint:
        axes = {'x': [i/4 for i in range(-8, 9)], 'y': [i/4 for i in range(-6, 7)]}
        start.append(.25)
    params = [dict(name=name, lower=-2., upper=2., initial=x, prior_mean=x if adaptive else 0., prior_sd=1.)
              for name, x in zip(axes, start)]
    experiments = []
    for role in ('train', 'holdout'):
        spec = dict(parameters=list(axes), responses=['r_' + k for k in axes],
                    deterministic=True, command=[sys.executable, 'model.py'],
                    inputs={'model.py': str(model)},
                    identity=dict(solver_revision='double-well-v1', configuration_id=role,
                                  data_id=role, environment_id='local', seed=1))
        task.write(root/(role+'.json'), spec)
        experiments.append(dict(name=role, role=role, spec=role+'.json',
                                observed=[0. if role == 'train' else .1]*len(axes),
                                sigma=[1.]*len(axes)))
    problem = root/'problem.json'
    task.write(problem, dict(schema=1, parameters=params, experiments=experiments,
                             options=dict(budget=40, iterations=10, fd_step=1e-5,
                                          gradient_tolerance=1e-7)))
    if adaptive:
        task.prepare(problem, root/'job')
        task.run(root/'job')
        req, view = root/'design.json', root/'design-view.json'
        task.write(req, dict(schema=gui.REQUEST, kind='profile-design',
                             evidence=dict(root='job', cutoff=.5, axis_points=11,
                                           max_model_callbacks=161)))
        gui.publish(view, gui.build(req, view))
        digest = profile_design.export(req, view, root/'profile-request.json')
        request = task.read(root/'profile-request.json')
    else:
        request = dict(schema=profile.REQUEST, axes=axes, starts=[start], cutoff=.5,
                       max_model_callbacks=261)
        digest = profile.preview(problem, request)[0]['plan_sha256']
    profile.execute(problem, request, root/'run', digest)

    req, view = root/'request.json', root/'view.json'
    task.write(req, dict(schema=gui.REQUEST, kind='profile-sweep',
                         evidence=dict(root='run', cutoffs=[.16, .5, .9, 1.1, 1.75, 3.])))
    gui.publish(view, gui.build(req, view))
    profile_report.export(req, view, root/'report.html')
    print(root/'report.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new directory')
    parser.add_argument('--joint', action='store_true')
    parser.add_argument('--adaptive', action='store_true', help='design the grid from a local inverse fit')
    args = parser.parse_args()
    example(args.output, args.joint, args.adaptive)
