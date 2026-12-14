"""Finalize a complete sensitivity campaign with its evaluation identity."""
import argparse
from pathlib import Path
import subprocess

import collect_design_responses as collection
import design_receipts as dr


def finalize(cli, space, manifest, plan, shards):
    """Collect once, replay native reductions, and bind their provenance.

    No physical solver or scheduler is called. The receipt is independent
    of shard order, partitioning, and identical retries.
    """
    status, responses = collection.collect(manifest, plan, shards)
    dr.require(status['complete'] and responses is not None,
               'incomplete response collection')
    response_sha = dr.digest(dr.canonical(responses))
    dr.require(status['responses_sha256'] == response_sha,
               'collection response digest mismatch')
    result = dr.replay(cli, space, manifest, responses)
    dr.require(result['design_sha256'] == plan['design_sha256'] and
               result['responses_sha256'] == response_sha,
               'native replay identity mismatch')
    body = {
        'schema': 'eonopt.sensitivity-delivery.v1',
        'design_sha256': manifest['design_sha256'],
        'collection_sha256': plan['collection_sha256'],
        'evaluation_sha256': plan['evaluation_sha256'],
        'responses_sha256': response_sha,
        'sensitivity_sha256': dr.digest(dr.canonical(result)),
        'sensitivity': result,
    }
    return dict(body, delivery_sha256=dr.digest(dr.canonical(body)))


def verify(cli, space, manifest, plan, shards, receipt):
    expected = finalize(cli, space, manifest, plan, shards)
    dr.require(dr.canonical(receipt) == dr.canonical(expected),
               'sensitivity delivery mismatch')
    return expected


def shard_paths(explicit, folder):
    paths = list(explicit)
    if folder is not None:
        dr.require(folder.is_dir(), 'shards directory not found')
        for path in folder.glob('*.json'):
            paths.append(path)
            dr.require(len(paths) <= collection.MAX_SHARDS, 'shard count limit')
    dr.require(len(paths) <= collection.MAX_SHARDS, 'shard count limit')
    return sorted({p.resolve(strict=True) for p in paths})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('finalize', 'verify'):
        cmd = sub.add_parser(name)
        for arg in ('cli', 'space', 'manifest', 'plan'):
            cmd.add_argument('--' + arg, type=Path, required=True)
        cmd.add_argument('--shard', type=Path, action='append', default=[])
        cmd.add_argument('--shards-dir', type=Path)
        cmd.add_argument('--' + ('output' if name == 'finalize' else 'receipt'),
                         type=Path, required=True)
    a = parser.parse_args()
    try:
        cli = a.cli.resolve(strict=True)
        paths = shard_paths(a.shard, a.shards_dir)
        inputs = [cli, a.space, a.manifest, a.plan, *paths]
        if a.command == 'finalize':
            out = a.output.resolve()
            dr.require(all(out != p.resolve() for p in inputs), 'output aliases input')
            if a.shards_dir is not None:
                # A receipt is not a response shard. Never publish one into
                # a directory that subsequent collection will scan.
                dr.require(a.shards_dir.resolve() not in (out, *out.parents),
                           'output inside shards directory')
        manifest = collection.read_json(a.manifest)
        plan = collection.read_json(a.plan)
        space = dr.bounded_read(a.space)
        shards = collection.read_shards(paths)
        if a.command == 'finalize':
            result = finalize(cli, space, manifest, plan, shards)
            dr.atomic_json(a.output, result)
        else:
            receipt = collection.read_json(a.receipt)
            verify(cli, space, manifest, plan, shards, receipt)
            print('sensitivity delivery verified: ' + receipt['delivery_sha256'])
    except (ValueError, OSError, OverflowError, RecursionError,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
