"""Offline independent statistical audit of an EONOpt sensitivity delivery."""
import argparse
from decimal import DecimalException
from pathlib import Path
import math

import collect_design_responses as collection
import design_receipts as dr
import sensitivity_delivery as delivery
import sensitivity_reference as reference

REL_TOL = 5e-8
ABS_TOL = 2e-10


def same(a, b):
    return dr.canonical(a) == dr.canonical(b)


def compare_indices(method, actual, expected):
    dr.require(isinstance(actual, dict) and set(actual) == set(expected),
               'native index fields mismatch')
    errors = []
    for key, ref in expected.items():
        if key == 'variance':
            got = actual[key]
            dr.require(collection.finite(got) and got > 0 and
                       math.isclose(got, ref, rel_tol=REL_TOL, abs_tol=0.),
                       'independent Sobol variance mismatch')
            errors.append(abs(got / ref - 1.))
            continue
        got = actual[key]
        dr.require(isinstance(got, list) and len(got) == len(ref) and
                   all(collection.finite(x) for x in got), 'invalid native index vector')
        for j, (a, b) in enumerate(zip(got, ref)):
            if key in ('total', 'mean_absolute', 'standard_deviation'):
                dr.require(a >= 0, 'negative native nonnegative statistic')
            # Morris effect statistics share response units; scale the absolute
            # floor by the independent effect magnitude, not by a fixed unit.
            scale = (max(expected['mean_absolute'][j], expected['standard_deviation'][j])
                     if method == 'morris' else 1.)
            denom = max(scale, abs(a), abs(b))
            if denom == 0.:
                error = 0.
            else:
                error = abs(a / denom - b / denom)
            allowed = (REL_TOL * max(abs(a) / denom, abs(b) / denom) +
                       ABS_TOL * (scale / denom)) if denom else 0.
            dr.require(error <= allowed, f'independent {method} {key}[{j}] mismatch')
            errors.append(error)
    return max(errors, default=0.)


def audit(space, manifest, plan, shards, receipt):
    """Trust external plan and points, but not self-consistent receipt hashes."""
    status, responses = collection.collect(manifest, plan, shards)
    dr.require(status['complete'] and responses is not None, 'incomplete response collection')
    dr.require(dr.digest(space) == manifest['space_sha256'], 'parameter space digest mismatch')
    outputs, table = dr.ordered_table(manifest, responses)
    response_sha = dr.digest(dr.canonical(responses))
    dr.require(status['responses_sha256'] == response_sha, 'response digest mismatch')
    dr.require(isinstance(receipt, dict) and set(receipt) ==
               {'schema', 'design_sha256', 'collection_sha256', 'evaluation_sha256',
                'responses_sha256', 'sensitivity_sha256', 'sensitivity', 'delivery_sha256'},
               'invalid delivery fields')
    result = receipt['sensitivity']
    body = {k: v for k, v in receipt.items() if k != 'delivery_sha256'}
    dr.require(receipt['delivery_sha256'] == dr.digest(dr.canonical(body)),
               'delivery digest mismatch')
    metadata = {'schema': 'eonopt.sensitivity-delivery.v1',
                'design_sha256': manifest['design_sha256'],
                'collection_sha256': plan['collection_sha256'],
                'evaluation_sha256': plan['evaluation_sha256'],
                'responses_sha256': response_sha,
                'sensitivity_sha256': dr.digest(dr.canonical(result))}
    dr.require(all(same(receipt[k], v) for k, v in metadata.items()), 'delivery binding mismatch')
    expected_meta = {'schema': 'eonopt.sensitivity.v1',
                     'design_sha256': manifest['design_sha256'],
                     'responses_sha256': response_sha,
                     'parameters': manifest['parameters'], 'method': manifest['method'],
                     'row_count': len(table)}
    dr.require(isinstance(result, dict) and set(result) == set(expected_meta) | {'outputs'} and
               all(same(result[k], v) for k, v in expected_meta.items()),
               'sensitivity metadata mismatch')
    actual = result['outputs']
    dr.require(isinstance(actual, list) and len(actual) == len(outputs),
               'sensitivity output count mismatch')
    for got, meta in zip(actual, outputs):
        dr.require(isinstance(got, dict) and set(got) == {'name', 'unit', 'indices'} and
                   all(same(got[k], v) for k, v in meta.items()), 'sensitivity output identity mismatch')
    refs = reference.reconstruct(space, manifest['method'], manifest['count'], manifest['levels'],
                                 manifest['parameters'], manifest['points'], table)
    reports = []
    for meta, got, ref in zip(outputs, actual, refs):
        error = compare_indices(manifest['method'], got['indices'], ref)
        reports.append(dict(meta, reference=ref, max_scaled_difference=error))
    report = {'schema': 'eonopt.sensitivity-audit.v1',
              'delivery_sha256': receipt['delivery_sha256'],
              'design_sha256': manifest['design_sha256'],
              'collection_sha256': plan['collection_sha256'],
              'evaluation_sha256': plan['evaluation_sha256'],
              'responses_sha256': response_sha, 'method': manifest['method'],
              'row_count': len(table), 'parameters': manifest['parameters'],
              'relative_tolerance': REL_TOL, 'absolute_scale_tolerance': ABS_TOL,
              'normalized_grid_tolerance': reference.GRID_TOLERANCE,
              'outputs': reports, 'passed': True}
    return dict(report, audit_sha256=dr.digest(dr.canonical(report)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('space', 'manifest', 'plan', 'receipt', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--shard', type=Path, action='append', default=[])
    parser.add_argument('--shards-dir', type=Path)
    args = parser.parse_args()
    try:
        paths = delivery.shard_paths(args.shard, args.shards_dir)
        inputs = [args.space, args.manifest, args.plan, args.receipt, *paths]
        out = args.output.resolve()
        dr.require(all(out != p.resolve() for p in inputs), 'output aliases input')
        if args.shards_dir is not None:
            dr.require(args.shards_dir.resolve() not in (out, *out.parents),
                       'output inside shards directory')
        result = audit(dr.bounded_read(args.space), collection.read_json(args.manifest),
                       collection.read_json(args.plan), collection.read_shards(paths),
                       collection.read_json(args.receipt))
        dr.atomic_json(args.output, result)
    except (ValueError, OSError, OverflowError, RecursionError, DecimalException) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
