"""Audited, nested two-fidelity Sobol report. Never creates high-fidelity rows."""
import argparse
from decimal import DecimalException
from pathlib import Path

import collect_design_responses as collection
import design_receipts as dr
import sensitivity_audit as sa
import sensitivity_delivery as delivery
import sensitivity_growth as growth
import sensitivity_multifidelity as mf


def digest(x):
    return dr.digest(dr.canonical(x))


def collect_audited(space, manifest, plan, shards, receipt):
    status, responses = collection.collect(manifest, plan, shards)
    dr.require(status['complete'] and responses is not None, 'incomplete fidelity collection')
    meta, table = dr.ordered_table(manifest, responses)
    canonical_shard = {'schema': 'eonopt.response-shard.v1',
                       'collection_sha256': plan['collection_sha256'], 'rows': responses['rows']}
    audit = sa.audit(space, manifest, plan, [canonical_shard], receipt)
    return meta, table, {'design_sha256': manifest['design_sha256'],
                         'collection_sha256': plan['collection_sha256'],
                         'evaluation_sha256': plan['evaluation_sha256'],
                         'responses_sha256': status['responses_sha256'],
                         'delivery_sha256': receipt['delivery_sha256'],
                         'audit_sha256': audit['audit_sha256']}, audit


def report(space, low_manifest, low_plan, low_shards, low_receipt,
           high_manifest, high_plan, high_shards, high_receipt, *,
           max_new_rows, cost_per_high_row, cost_budget):
    for manifest in (low_manifest, high_manifest):
        collection.validate_design(manifest)
        dr.require(manifest['method'] == 'sobol', 'two-level estimator requires Sobol designs')
        dr.require(manifest['space_sha256'] == dr.digest(space), 'space identity mismatch')
    for field in ('parameters', 'seed', 'levels', 'cli_sha256', 'space_sha256'):
        dr.require(dr.canonical(low_manifest[field]) == dr.canonical(high_manifest[field]),
                   'fidelity design identity mismatch: ' + field)
    n, m, d = low_manifest['count'], high_manifest['count'], len(low_manifest['parameters'])
    allocation = mf.budget(n, m, d, max_new_rows, cost_per_high_row, cost_budget)
    if m == n:
        dr.require(dr.canonical(low_manifest) == dr.canonical(high_manifest),
                   'equal-count fidelity designs differ')
        mapping = list(range(len(high_manifest['row_ids'])))
    else:
        mapping = growth.nested_mapping('sobol', d, m, n,
                                       high_manifest['points'], low_manifest['points'])
    dr.require(isinstance(low_plan, dict) and isinstance(high_plan, dict) and
               low_plan.get('evaluation_sha256') != high_plan.get('evaluation_sha256'),
               'distinct fidelity evaluation identities required')
    low_meta, low, low_ids, low_audit = collect_audited(
        space, low_manifest, low_plan, low_shards, low_receipt)
    high_meta, high, high_ids, high_audit = collect_audited(
        space, high_manifest, high_plan, high_shards, high_receipt)
    dr.require(dr.canonical(low_meta) == dr.canonical(high_meta), 'fidelity output names/units differ')
    values = mf.analyze(low, high, n, m, d)
    outputs = []
    for meta, item, lo, hi in zip(low_meta, values, low_audit['outputs'], high_audit['outputs']):
        for key, audited in (('low_full', lo), ('high_observed', hi)):
            dr.require(item[key]['estimate'] is not None, 'observed fidelity estimate unavailable')
            sa.compare_indices('sobol', item[key]['estimate'], audited['reference'])
        outputs.append(dict(meta, **item))
    pairs = [[high_manifest['row_ids'][i], low_manifest['row_ids'][j]]
             for i,j in enumerate(mapping)]
    body = {'schema': 'eonopt.sensitivity-multifidelity.v1', 'method': 'sobol',
            'estimator': 'unit_coefficient_variance_and_jansen_moment_difference',
            'space_sha256': dr.digest(space), 'parameters': low_manifest['parameters'],
            'low_count': n, 'high_count': m, 'paired_rows': m*(d+2),
            'low': low_ids, 'high': high_ids, 'pair_mapping_sha256': digest(pairs),
            'allocation': allocation, 'outputs': outputs,
            'scope': 'exploratory finite-sample correction; observed high results remain separate; '
                     'no high response synthesis, convergence or variance-reduction guarantee'}
    return dict(body, multifidelity_sha256=digest(body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--space', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    for fidelity in ('low','high'):
        for name in ('manifest','plan','receipt'):
            parser.add_argument('--'+fidelity+'-'+name, type=Path, required=True)
        parser.add_argument('--'+fidelity+'-shard', type=Path, action='append', default=[])
        parser.add_argument('--'+fidelity+'-shards-dir', type=Path)
    for name in ('max-new-rows','cost-per-high-row','cost-budget'):
        parser.add_argument('--'+name, type=int, required=True)
    a = parser.parse_args()
    try:
        inputs = [a.space]
        data = []
        out = a.output.resolve()
        for f in ('low','high'):
            paths = delivery.shard_paths(getattr(a,f+'_shard'),getattr(a,f+'_shards_dir'))
            inputs.extend(paths)
            folder = getattr(a,f+'_shards_dir')
            if folder is not None:
                dr.require(folder.resolve() not in (out,*out.parents), 'output inside shards directory')
            manifest, plan, receipt = [getattr(a,f+'_'+k) for k in ('manifest','plan','receipt')]
            inputs.extend((manifest,plan,receipt))
            data.extend((collection.read_json(manifest), collection.read_json(plan),
                         collection.read_shards(paths), collection.read_json(receipt)))
        dr.require(all(out != p.resolve() for p in inputs), 'output aliases input')
        result = report(dr.bounded_read(a.space), *data, max_new_rows=a.max_new_rows,
                        cost_per_high_row=a.cost_per_high_row, cost_budget=a.cost_budget)
        dr.atomic_json(a.output,result)
    except (ValueError, OSError, OverflowError, RecursionError, DecimalException) as exc:
        parser.exit(1,f'error: {exc}\n')


if __name__ == '__main__':
    main()
