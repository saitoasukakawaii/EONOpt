"""Grow a complete audited Morris/Sobol campaign without recomputing old rows."""
import argparse
from decimal import DecimalException, localcontext
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import collect_design_responses as collection
import design_receipts as dr
import sensitivity_audit as sa
import sensitivity_delivery as delivery
import sensitivity_growth as growth
import sensitivity_reference as reference


def digest(value):
    return dr.digest(dr.canonical(value))


def shard(plan, rows):
    return {'schema': 'eonopt.response-shard.v1',
            'collection_sha256': plan['collection_sha256'], 'rows': rows}


def extend(cli, space, manifest, plan, shards, receipt, new_count, max_new_rows):
    """Construct a fresh design, trusted reuse shard and provenance receipt.

    The evaluation identity must describe the same deterministic model and
    environment. This does not authenticate the original worker or execute
    any physical evaluation; local/Slurm dispatch checks its own request identity.
    """
    collection.validate_design(manifest)
    dr.require(dr.digest(space) == manifest['space_sha256'], 'parameter space digest mismatch')
    dr.require(dr.file_digest(cli) == manifest['cli_sha256'], 'native CLI identity mismatch')
    status, responses = collection.collect(manifest, plan, shards)
    dr.require(status['complete'] and responses is not None, 'incomplete source collection')
    outputs, _ = dr.ordered_table(manifest, responses)
    d = len(manifest['parameters'])
    old_rows, new_rows = growth.counts(manifest['method'], d, manifest['count'],
                                      new_count, len(outputs), max_new_rows)
    audited = sa.audit(space, manifest, plan, [shard(plan, responses['rows'])], receipt)
    expanded = dr.create_manifest(cli, space, manifest['method'], new_count,
                                  manifest['seed'], manifest['levels'])
    collection.validate_design(expanded)
    for key in ('method', 'seed', 'levels', 'space_sha256', 'cli_sha256', 'parameters'):
        dr.require(dr.canonical(expanded[key]) == dr.canonical(manifest[key]),
                   'expanded design identity mismatch: ' + key)
    dr.require(expanded['count'] == new_count, 'expanded count mismatch')
    mapping = growth.nested_mapping(manifest['method'], d, manifest['count'], new_count,
                                    manifest['points'], expanded['points'])
    params = reference.parameter_space(space, expanded['parameters'])
    for point in expanded['points']:
        dr.require(all(lo <= x <= hi for x, (_, lo, hi, _) in zip(point, params)),
                   'expanded physical point outside bounds')
    if manifest['method'] == 'sobol':
        reference.sobol_geometry(expanded['points'], new_count, d)
    else:
        with localcontext() as ctx:
            ctx.prec = 80
            reference.morris_edges(expanded['points'], params, new_count, manifest['levels'])
    next_plan = collection.make_plan(expanded, outputs, plan['evaluation_sha256'])
    reused = shard(next_plan, growth.rebind_rows(manifest['row_ids'], expanded['row_ids'],
                                                 mapping, responses['rows'], len(outputs)))
    next_status, complete = collection.collect(expanded, next_plan, [reused])
    dr.require(complete is None and next_status['received'] == old_rows and
               len(next_status['missing_row_ids']) == new_rows - old_rows,
               'expanded collection row accounting mismatch')
    pairs = [[old, expanded['row_ids'][j]] for old, j in zip(manifest['row_ids'], mapping)]
    body = {'schema': 'eonopt.sensitivity-extension.v1',
            'method': manifest['method'], 'old_count': manifest['count'],
            'new_count': new_count, 'reused_rows': old_rows,
            'pending_rows': new_rows - old_rows, 'max_new_rows': max_new_rows,
            'space_sha256': manifest['space_sha256'], 'cli_sha256': manifest['cli_sha256'],
            'evaluation_sha256': plan['evaluation_sha256'],
            'source_design_sha256': manifest['design_sha256'],
            'source_collection_sha256': plan['collection_sha256'],
            'source_responses_sha256': status['responses_sha256'],
            'source_delivery_sha256': receipt['delivery_sha256'],
            'source_audit_sha256': audited['audit_sha256'],
            'design_sha256': expanded['design_sha256'],
            'collection_sha256': next_plan['collection_sha256'],
            'manifest_sha256': digest(expanded), 'plan_sha256': digest(next_plan),
            'reused_shard_sha256': digest(reused), 'mapping_sha256': digest(pairs),
            'pending_row_ids_sha256': digest(next_status['missing_row_ids'])}
    return {'manifest.json': expanded, 'plan.json': next_plan, 'shards/reused.json': reused,
            'extension.json': dict(body, extension_sha256=digest(body))}


def publish(workspace, space, files):
    """Stage the entire new workspace before cooperative no-clobber publication."""
    workspace = Path(workspace)
    dr.require(not workspace.is_symlink(), 'workspace is a symlink')
    workspace = workspace.resolve()
    dr.require(workspace.parent.is_dir(), 'workspace parent must exist')
    lock = workspace.with_name('.' + workspace.name + '.extension-lock')
    try:
        lock.mkdir()
    except FileExistsError:
        raise ValueError('workspace publication locked; inspect before recovery') from None
    stage = None
    try:
        dr.require(not workspace.exists() and not workspace.is_symlink(), 'workspace already exists')
        stage = Path(tempfile.mkdtemp(prefix='.eonopt-extension-', dir=workspace.parent))
        (stage / 'shards').mkdir()
        (stage / 'space.txt').write_bytes(space)
        for name, value in files.items():
            dr.atomic_json(stage / name, value)
        dr.require(not workspace.exists() and not workspace.is_symlink(), 'workspace already exists')
        os.rename(stage, workspace)
        stage = None
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        lock.rmdir()


def verify_workspace(workspace, space, files):
    """Check inherited artifacts, not later solver shards."""
    root = Path(workspace).resolve(strict=True)
    dr.require(root.is_dir(), 'workspace directory required')
    dr.require(dr.bounded_read(root / 'space.txt') == space, 'workspace space mismatch')
    for name, expected in files.items():
        actual = collection.read_json(root / name)
        dr.require(dr.canonical(actual) == dr.canonical(expected),
                   'workspace artifact mismatch: ' + name)
    return files['extension.json']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'verify'):
        cmd = sub.add_parser(command)
        for name in ('cli', 'space', 'manifest', 'plan', 'receipt', 'workspace'):
            cmd.add_argument('--' + name, type=Path, required=True)
        cmd.add_argument('--shard', type=Path, action='append', default=[])
        cmd.add_argument('--shards-dir', type=Path)
        cmd.add_argument('--new-count', type=int, required=True)
        cmd.add_argument('--max-new-rows', type=int, required=True)
    a = parser.parse_args()
    try:
        paths = delivery.shard_paths(a.shard, a.shards_dir)
        cli = a.cli.resolve(strict=True)
        root = a.workspace.resolve()
        inputs = [cli, a.space, a.manifest, a.plan, a.receipt, *paths]
        dr.require(all(root not in (p.resolve(), *p.resolve().parents) for p in inputs),
                   'workspace contains or aliases source input')
        if a.shards_dir is not None:
            folder = a.shards_dir.resolve()
            dr.require(folder not in (root, *root.parents) and root not in folder.parents,
                       'use separate source and destination shard directories')
        if a.command == 'prepare':
            dr.require(not a.workspace.is_symlink() and not root.exists(), 'workspace already exists')
        space = dr.bounded_read(a.space)
        files = extend(cli, space, collection.read_json(a.manifest), collection.read_json(a.plan),
                       collection.read_shards(paths), collection.read_json(a.receipt),
                       a.new_count, a.max_new_rows)
        if a.command == 'prepare':
            publish(a.workspace, space, files)
        else:
            verify_workspace(root, space, files)
        print(dr.canonical(files['extension.json']).decode('ascii'))
    except (ValueError, OSError, OverflowError, RecursionError, DecimalException,
            subprocess.SubprocessError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
