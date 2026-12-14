"""Identity-bound offline sensitivity sampling uncertainty and prefix diagnostics."""
import argparse
from decimal import DecimalException
from pathlib import Path

import collect_design_responses as collection
import design_receipts as dr
import sensitivity_audit as sa
import sensitivity_delivery as delivery
import sensitivity_sampling as sampling


def report(space, manifest, plan, shards, receipt, *,
           replicates=400, seed=0, confidence=.95, prefixes=None):
    status, responses = collection.collect(manifest, plan, shards)
    dr.require(status['complete'] and responses is not None,
               'incomplete response collection')
    outputs, table = dr.ordered_table(manifest, responses)
    # Check the sampling budget before running the independent delivery audit.
    sampling.controls(manifest['count'], len(manifest['parameters']), len(outputs),
                      manifest['method'], replicates, seed, confidence, prefixes)
    canonical_shard = {'schema': 'eonopt.response-shard.v1',
                       'collection_sha256': plan['collection_sha256'],
                       'rows': responses['rows']}
    audited = sa.audit(space, manifest, plan, [canonical_shard], receipt)
    value = sampling.analyze(space, manifest['method'], manifest['count'],
                             manifest['levels'], manifest['parameters'],
                             manifest['points'], table, replicates=replicates,
                             seed=seed, confidence=confidence, prefixes=prefixes)
    named = []
    for meta, item, audited_output in zip(outputs, value.pop('outputs'), audited['outputs']):
        # The bootstrap implementation uses a different variance decomposition.
        # Require its full-design estimate to agree with the independent audit.
        sa.compare_indices(manifest['method'], item['estimate'], audited_output['reference'])
        named.append(dict(meta, **item))
    body = dict(value, schema='eonopt.sensitivity-sampling.v1',
                delivery_sha256=receipt['delivery_sha256'],
                audit_sha256=audited['audit_sha256'],
                design_sha256=manifest['design_sha256'],
                collection_sha256=plan['collection_sha256'],
                evaluation_sha256=plan['evaluation_sha256'],
                responses_sha256=status['responses_sha256'],
                row_count=len(table), parameters=manifest['parameters'],
                scope='pointwise empirical percentile intervals and nested-prefix diagnostics; '
                      'not a convergence certificate or physical-model uncertainty',
                outputs=named)
    return dict(body, sampling_sha256=dr.digest(dr.canonical(body)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('space', 'manifest', 'plan', 'receipt', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--shard', type=Path, action='append', default=[])
    parser.add_argument('--shards-dir', type=Path)
    parser.add_argument('--replicates', type=int, default=400)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--confidence', type=float, default=.95)
    parser.add_argument('--prefix-count', type=int, action='append')
    args = parser.parse_args()
    try:
        paths = delivery.shard_paths(args.shard, args.shards_dir)
        inputs = [args.space, args.manifest, args.plan, args.receipt, *paths]
        out = args.output.resolve()
        dr.require(all(out != p.resolve() for p in inputs), 'output aliases input')
        if args.shards_dir is not None:
            dr.require(args.shards_dir.resolve() not in (out, *out.parents),
                       'output inside shards directory')
        value = report(dr.bounded_read(args.space), collection.read_json(args.manifest),
                       collection.read_json(args.plan), collection.read_shards(paths),
                       collection.read_json(args.receipt), replicates=args.replicates,
                       seed=args.seed, confidence=args.confidence, prefixes=args.prefix_count)
        dr.atomic_json(args.output, value)
    except (ValueError, OSError, OverflowError, RecursionError, DecimalException) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
