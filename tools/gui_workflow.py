"""Bind independently audited native, external inverse and sensitivity views.

Trusted local evidence only; no model or native executable dispatch.
"""
import argparse
from pathlib import Path
import re
import gui_parameters as gp
import gui_view as gui

REQUEST = 'eonopt.gui-workflow-request.v1'
SCHEMA = 'eonopt.gui-workflow.v1'


def _preflight(raw, request, output):
    """Resolve the whole request before replaying any provider evidence."""
    gp.require(isinstance(raw, dict) and set(raw) == {'schema', 'entries'} and
               raw['schema'] == REQUEST and isinstance(raw['entries'], list) and
               1 <= len(raw['entries']) <= 32, 'invalid workflow request')
    seen = set()
    children = []
    for row in raw['entries']:
        gp.require(isinstance(row, dict) and set(row) == {
            'model_id', 'case_id', 'kind', 'request', 'expected_envelope_sha256'},
            'invalid workflow entry')
        model, case = gp.name(row['model_id']), gp.name(row['case_id'])
        gp.require((model, case) not in seen, 'duplicate workflow model/case')
        seen.add((model, case))
        kind = row['kind']
        gp.require(isinstance(kind, str) and kind in gui.PROVIDERS, 'invalid workflow provider')
        expected = row['expected_envelope_sha256']
        gp.require(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected),
                   'invalid approved child digest')
        rel = row['request']
        gp.require(isinstance(rel, str) and bool(rel) and '\x00' not in rel, 'invalid child request path')
        path = (request.parent / rel).resolve(strict=True)
        gp.require(path != request and path != output and path.is_file(), 'workflow request alias')
        actual_kind, args = gui.resolve_request(path, output)
        gp.require(actual_kind == kind, 'workflow provider mismatch')
        children.append((model, case, kind, args, expected))
    return children


def build(request, output):
    request = Path(request).resolve(strict=True)
    output = Path(output).resolve()
    gp.require(output != request, 'output aliases workflow request')
    raw = gui.read(request, gui.REQUEST_LIMIT)
    children = _preflight(raw, request, output)
    entries = []
    total = 0
    for model, case, kind, args, expected in children:
        envelope = gui.envelope(kind, gui.audit_payload(kind, args))
        gp.require(envelope['envelope_sha256'] == expected, 'approved child envelope mismatch')
        total += len(gui.canonical(envelope))
        gp.require(total < gui.VIEW_LIMIT, 'workflow byte limit')
        entries.append({'model_id': model, 'case_id': case, 'kind': kind, 'envelope': envelope})
    body = {'schema': SCHEMA, 'request_sha256': gui.digest(raw), 'entries': entries,
            'scope': 'independently audited provider views; no joint fit, cross-provider statistical equivalence, native dispatch or clinical certificate'}
    result = dict(body, workflow_sha256=gui.digest(body))
    gp.require(len(gui.canonical(result))+1 <= gui.VIEW_LIMIT, 'workflow byte limit')
    return result


def verify(request, output):
    expected = build(request, output)
    gp.require(gui.canonical(gui.read(output, gui.VIEW_LIMIT)) == gui.canonical(expected),
               'workflow differs from recomputed evidence')
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('build', 'verify'):
        p = sub.add_parser(command)
        p.add_argument('--request', type=Path, required=True)
        p.add_argument('--workflow', type=Path, required=True)
    a = parser.parse_args()
    try:
        value = build(a.request, a.workflow) if a.command == 'build' else verify(a.request, a.workflow)
        if a.command == 'build':
            gui.publish(a.workflow, value)
        print(value['workflow_sha256'])
    except Exception as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
