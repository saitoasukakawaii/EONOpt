"""Render a verified profile-sweep GUI view as a standalone, script-free report."""
import argparse
from html import escape
from io import BytesIO
import math
from pathlib import Path

import gui_view as gui


STYLE = """
*{box-sizing:border-box}
body{margin:0;color:#192f43;background:#f4f5f2;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:4vw 3vw}
header,footer,section{border-top:1px solid #c9d4d4;padding:18px 0}
header{border-top:4px solid #123d52}
small,summary{color:#116963;font-weight:650;letter-spacing:.06em}
h1{font-size:clamp(26px,4vw,42px);line-height:1.15;margin:12px 0;letter-spacing:-.04em;overflow-wrap:anywhere}
p,footer{color:#47606c;margin:6px 0}
input{position:absolute;opacity:0;width:1px;height:1px}
label{display:inline-block;margin:0 6px 10px 0;padding:6px 14px;border:1px solid #9aadb3;
border-radius:20px;cursor:pointer;font-variant-numeric:tabular-nums}
label:hover{background:#d8eeeb}
input:focus-visible+label{outline:3px solid #b55822;outline-offset:2px}
input:checked+label{background:#123d52;color:white;border-color:#123d52}
section{display:none;grid-template-columns:minmax(0,3fr) minmax(220px,1fr);gap:24px;align-items:start}
figure{margin:0;border:1px solid #d3dede;border-radius:12px;background:white;padding:12px}
figcaption{font-size:14px;color:#48616d;padding:6px 12px}
svg{width:100%;display:block;overflow:visible;font:14px system-ui,sans-serif;fill:#425867}
.grid{stroke:#e0e7e7}.line{fill:none;stroke:#183e55;stroke-width:2}
.contour{fill:none;stroke:#007871;stroke-width:2.7;stroke-linejoin:round}
.cut{stroke:#bb5421;stroke-width:2;stroke-dasharray:6 5}
.accept{fill:#007871}.reject{fill:#9eafb9}.warn{fill:#bb5421}
.missing{stroke:#bb5421;fill:none;stroke-width:2}
.gap{fill:#ffe4c6;stroke:#eaa96b;stroke-width:.6}
dl{margin:6px 0 18px}dt,dd{padding:7px 0;border-bottom:1px solid #d6dede}
dt{float:left;clear:left;border:none}dd{text-align:right;font-weight:650;margin:0}
code{overflow-wrap:anywhere;font-size:13px}
summary{cursor:pointer}li{margin:6px 0}
@media(max-width:760px){section{grid-template-columns:1fr}figure{padding:3px}}
"""


def _scale(lo, hi, start, end):
    gui.require(math.isfinite(hi - lo) and hi > lo, 'unsupported plot range')
    return lambda v: start + (v - lo) / (hi - lo) * (end - start)


def _plot(data, level):
    axes = data['axes']
    joint = len(axes) == 2
    cutoff = level['cutoff']
    values = data['delta_chi2']
    xs = axes[0]
    ys = axes[1] if joint else [0, max(data['levels'][-1]['cutoff'],
                                      max((v for v in values if v is not None), default=0))]
    x = _scale(xs[0], xs[-1], 100, 662)
    y = _scale(ys[0], ys[-1], 366, 28)
    yname = escape(data['axis_order'][1]) if joint else 'Δχ²'
    xname = escape(data['axis_order'][0])
    yield f'<svg viewBox="0 0 720 442" role="img"><title>{yname} versus {xname}, Δχ² ≤ {cutoff}</title>'
    for k in range(5):
        a = xs[0] + k/4 * (xs[-1]-xs[0])
        b = ys[0] + k/4 * (ys[-1]-ys[0])
        yield f'<path class="grid" d="M{x(a)} 28V366 M100 {y(b)}H662"/>'
        yield f'<text x="{x(a)}" y="394" text-anchor="middle">{a:.5g}</text>'
        yield f'<text x="87" y="{y(b)+5}" text-anchor="end">{b:.5g}</text>'
    yield f'<text x="381" y="428" text-anchor="middle">{xname}</text>'
    yield f'<text x="100" y="17">{yname}</text>'

    if joint:
        for i, j in level['incomplete_cells'] + level['ambiguous_cells']:
            yield (f'<rect class="gap" x="{x(xs[i])}" y="{y(ys[j+1])}" '
                   f'width="{x(xs[i+1])-x(xs[i])}" height="{y(ys[j])-y(ys[j+1])}"/>')
        for path in level['paths']:
            coords = ' '.join(f'{x(a):.4f},{y(b):.4f}' for a, b in path['vertices'])
            yield f'<polyline class="contour" points="{coords}"/>'
    else:
        yield f'<path class="cut" d="M100 {y(cutoff)}H662"/>'
        for i, (a, b) in enumerate(zip(values, values[1:])):
            if a is not None and b is not None:
                yield f'<path class="line" d="M{x(xs[i])} {y(a)}L{x(xs[i+1])} {y(b)}"/>'

    for i, d in enumerate(values):
        a, b = (xs[i//len(ys)], ys[i%len(ys)]) if joint else (xs[i], d)
        u, v = x(a), y(b) if b is not None else 366
        if d is None:
            yield f'<path class="missing" d="M{u-4} {v-4}l8 8m-8 0l8 -8"/>'
        else:
            cls = 'accept' if d <= cutoff else 'reject'
            coords = f'{a:g}, {b:g}' if joint else f'{a:g}'
            yield (f'<circle class="{cls}" cx="{u:.4f}" cy="{v:.4f}" r="{2.6 if joint else 4}">'
                   f'<title>{coords} · Δχ² {d:.6g}</title></circle>')
    if not joint:
        for c in level['crossings']:
            yield (f'<circle class="warn" cx="{x(c["estimate"])}" cy="{y(cutoff)}" r="4">'
                   f'<title>Estimated crossing {c["estimate"]:.8g}</title></circle>')
    yield '</svg>'


def _panel(data, level, i):
    joint = len(data['axes']) == 2
    groups = level['components']
    caption = ('Teal lines trace sampled contours. Shaded cells have missing fits or ambiguous crossings.'
               if joint else 'The dashed line marks the cutoff. Orange dots estimate crossings.')
    yield f'<section id="panel{i}"><figure>'
    yield from _plot(data, level)
    yield f'<figcaption>{caption} Green samples meet the cutoff. Crosses mark unresolved fits.</figcaption></figure>'
    yield '<aside><small>SAMPLED REGION</small><dl>'
    rows = [('Inside', f"{level['inside_count']} / {len(data['delta_chi2'])}"),
            ('Components', len(groups)), ('Unresolved', data['unresolved_count'])]
    if joint:
        closed = sum(p['closed'] for p in level['paths'])
        rows.extend([('Closed paths', closed), ('Open paths', len(level['paths']) - closed),
                     ('Edge components', sum(g['touches_grid_edge'] for g in groups)),
                     ('Ambiguous cells', len(level['ambiguous_cells'])),
                     ('Incomplete cells', len(level['incomplete_cells'])),
                     ('Branch vertices', len(level['branch_vertices']))])
    else:
        rows.append(('Crossing brackets', len(level['crossings'])))
    for key, value in rows:
        yield f'<dt>{key}</dt><dd>{value}</dd>'
    yield '</dl>'
    if 'refinement' in data:
        info, target = data['refinement'], level['refinement_target']
        if 'stage' in info:
            yield (f'<small>STAGE {info["stage"]}</small><p>{info["inherited_points"]} inherited points · '
                   f'{info["total_refinement_callbacks"]} total refinement callbacks</p>')
        yield (f'<small>REFINEMENT · {info["rounds"]} ROUNDS</small>'
               f'<p>{info["new_points"]} new points · {info["model_callbacks"]} / '
               f'{info["callback_upper_bound"]} callbacks</p>')
        if target is None:
            yield '<p>This cutoff was not targeted.</p>'
        elif not target['mixed_cells']:
            yield '<p>No resolved crossing at this cutoff.</p>'
        else:
            yield (f'<p>{target["wide_cells"]} of {target["mixed_cells"]} crossing cells '
                   f'exceed the requested widths.</p>')
        yield f'<p>Run stopped · {escape(info["stop_reason"].replace("_", " "))}</p>'
        if 'stability' in info and target:
            monitor = info['stability']
            check = next(t for t in monitor['levels'] if t['cutoff'] == level['cutoff'])
            status = escape(check['status'].replace('_', ' '))
            yield f'<small>BOUNDARY SHIFT</small><p>Last round · {status}</p>'
            if check['max_shift'] is not None:
                yield (f'<p>Normalized shift {check["max_shift"]:.4g} · '
                       f'limit {monitor["tolerance"]:.4g}</p>')
            yield f'<p>Stable rounds across all targets · {monitor["consecutive"]} / 2</p>'
            if monitor['skipped_next_points']:
                yield f'<p>Next round skipped · {monitor["skipped_next_points"]} points</p>'
    if i:
        previous = data['levels'][i-1]['cutoff']
        born = sum(not g['previous'] for g in groups)
        merged = sum(len(g['previous']) > 1 for g in groups)
        yield (f'<small>CHANGE FROM Δχ² = {previous}</small><dl>'
               f'<dt>Newly inside</dt><dd>{level["newly_inside"]}</dd>'
               f'<dt>New components</dt><dd>{born}</dd>'
               f'<dt>Merged groups</dt><dd>{merged}</dd></dl>')
    if joint:
        yield '<p>Open paths and edge components may extend beyond the sampled grid.</p>'
    else:
        if groups:
            yield '<details open><summary>Accepted sample ranges</summary><ul>'
            for g in groups:
                yield (f'<li>{g["first"]:.7g} – {g["last"]:.7g}<br>'
                       f'{g["left"]} / {g["right"]}</li>')
            yield '</ul></details>'
        if level['crossings']:
            yield '<details><summary>Estimates and brackets</summary><ul>'
            for c in level['crossings']:
                yield f'<li>{c["estimate"]:.7g} ∈ [{c["lower"]:.7g}, {c["upper"]:.7g}]</li>'
            yield '</ul></details>'
    yield '</aside></section>'


def _fragments(view):
    data = view['payload']
    levels = data['levels']
    rules = ''.join(f'#level{i}:checked~#panel{i}{{display:grid}}' for i in range(len(levels)))
    names = ' × '.join(map(escape, data['axis_order']))
    title = 'Joint profile' if len(data['axes']) == 2 else 'Parameter profile'
    yield f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EONOpt · {names} · Profile sweep</title><style>{STYLE}{rules}</style>
<main><header><small>EONOpt &nbsp; / &nbsp; PROFILE LIKELIHOOD</small>
<h1>{title} · {names}</h1><p>Baseline χ² {data['baseline_chi2']:.6g} · {len(data['delta_chi2'])} samples ·
Original cutoff {data['source']['original_cutoff']:g}</p></header>
<p>Choose a Δχ² cutoff</p>"""
    default = next((i for i, level in enumerate(levels)
                    if level['cutoff'] == data['source']['original_cutoff']), 0)
    for i, level in enumerate(levels):
        checked = ' checked' if i == default else ''
        yield (f'<input type="radio" name="level" id="level{i}"{checked}>'
               f'<label for="level{i}">{level["cutoff"]}</label>')
    for i, level in enumerate(levels):
        yield from _panel(data, level, i)
    yield (f'<footer>{escape(data["scope"])}<p>Verified view · '
           f'<code>{escape(view["envelope_sha256"])}</code></p></footer></main></html>')


def render(view):
    """Enforce the publication limit as repeated SVG panels expand the input."""
    with BytesIO() as output:
        for fragment in _fragments(view):
            data = fragment.encode('utf-8')
            gui.require(output.tell() + len(data) <= gui.VIEW_LIMIT, 'view byte limit')
            output.write(data)
        return output.getvalue()


def export(request, view, output):
    kind, _ = gui.resolve_request(request, output)
    gui.require(kind == 'profile-sweep', 'expected profile-sweep request')
    checked = gui.verify(request, view)
    gui.publish_bytes(output, render(checked))
    return checked['envelope_sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('request', 'view', 'html'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        print(export(args.request, args.view, args.html))
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
