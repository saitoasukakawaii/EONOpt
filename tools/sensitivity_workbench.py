"""Read-only parameter rankings and sample-size diagnostics for audited views."""
import gui_view as gui

SCHEMA = 'eonopt.sensitivity-workbench.v1'
METRIC = {'sobol': 'total', 'morris': 'mean_absolute'}


def ranks(values):
    """Competition ranks, preserving ties without rounding finite estimates."""
    positions = {}
    for position, value in enumerate(sorted(values, reverse=True), 1):
        positions.setdefault(value, position)
    return [positions[value] for value in values]


def panel(method, output):
    metric = METRIC[method]
    primary = next(series for series in output['series'] if series['statistic'] == metric)
    entries = primary['values']
    order = ranks([v['reference'] for v in entries])
    ranking = [dict(item, rank=rank) for item, rank in zip(entries, order)]
    ranking.sort(key=lambda row: row['rank'])
    history = []
    previous = None
    for step in output['prefixes']:
        estimate = step['estimate']
        values = estimate[metric] if estimate is not None else None
        current = ranks(values) if values is not None else None
        shift = None
        if current is not None and previous is not None:
            shift = max(abs(i - j) for i, j in zip(current, previous))
        history.append({'count': step['count'], 'scores': values, 'ranks': current,
                        'max_rank_shift': shift, 'max_scaled_change': step['max_scaled_change'],
                        'reason': step.get('reason')})
        previous = current
    return {'metric': metric, 'unit': primary['unit'], 'ranking': ranking,
            'series': output['series'], 'prefix_history': history,
            'interval_status': output['interval_status'],
            'valid_replicates': output['valid_replicates'],
            'invalid_replicates': output['invalid_replicates'],
            'max_scaled_audit_difference': output['max_scaled_audit_difference']}


def build(views):
    """Combine freshly re-audited payloads supplied by the GUI evidence adapter."""
    gui.require(views and set(views) <= set(METRIC), 'expected Sobol or Morris evidence')
    methods = sorted(views)
    base = views[methods[0]]
    sources = {}
    for method in methods:
        view = views[method]
        gui.envelope('sensitivity', view)
        gui.require(view['design']['method'] == method, 'workbench method mismatch')
        gui.require(view['parameters'] == base['parameters'] and
                    all(view['source'][k] == base['source'][k]
                        for k in ('space_sha256', 'evaluation_sha256')),
                    'incompatible parameter space or evaluation identity')
        gui.require([(o['name'], o['response_unit']) for o in view['outputs']] ==
                    [(o['name'], o['response_unit']) for o in base['outputs']],
                    'incompatible response names, units or order')
        sources[method] = {k: view[k] for k in ('source', 'design', 'sampling',
                                               'index_coordinate_system', 'view_sha256')}
    outputs = []
    for index, output in enumerate(base['outputs']):
        panels = {m: panel(m, views[m]['outputs'][index]) for m in methods}
        by_name = {m: {row['parameter']: row['rank'] for row in panels[m]['ranking']}
                   for m in methods}
        comparison = []
        for param in base['parameters']:
            name = param['name']
            positions = {m: by_name[m][name] for m in methods}
            gap = abs(positions['sobol'] - positions['morris']) if len(methods) == 2 else None
            comparison.append({'parameter': name, 'ranks': positions, 'absolute_rank_gap': gap})
        outputs.append({'name': output['name'], 'response_unit': output['response_unit'],
                        'methods': panels, 'comparison': comparison})
    body = {'schema': SCHEMA, 'parameters': base['parameters'], 'sources': sources,
            'outputs': outputs, 'qualification': base['qualification'],
            'scope': 'Ranks use audited reference estimates. Intervals are pointwise. '
                     'Prefix changes do not establish convergence or rank significance.'}
    return dict(body, view_sha256=gui.digest(body))
