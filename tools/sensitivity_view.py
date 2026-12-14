"""Read-only GUI data for independently audited Sobol/Morris campaigns."""
import argparse
from decimal import DecimalException
from pathlib import Path

import collect_design_responses as collection
import design_receipts as dr
import sensitivity_audit as sa
import sensitivity_delivery as delivery
import sensitivity_reference as reference
import sensitivity_uncertainty as uncertainty

SCHEMA = 'eonopt.sensitivity-view.v1'


def build(space, manifest, plan, shards, receipt, sampling=None):
    """Re-audit trusted raw evidence; optionally replay the bounded bootstrap."""
    status, responses = collection.collect(manifest, plan, shards)
    dr.require(status['complete'] and responses is not None, 'incomplete response collection')
    # Canonicalize once so one-shot shard iterators and identical retries
    # give exactly the same view and evidence identity.
    canonical_shard = {'schema': 'eonopt.response-shard.v1',
                       'collection_sha256': plan['collection_sha256'], 'rows': responses['rows']}
    checked = sa.audit(space, manifest, plan, [canonical_shard], receipt)
    replayed = None
    if sampling is not None:
        dr.require(isinstance(sampling, dict) and sampling.get('schema') == 'eonopt.sensitivity-sampling.v1' and
                   isinstance(sampling.get('prefix_counts'), list), 'invalid sampling report')
        # The upstream implementation enforces replicate, seed, prefix and
        # aggregate work limits before computing the statistics.
        dr.require(all(k in sampling for k in ('replicates', 'seed', 'confidence')), 'missing sampling controls')
        replayed = uncertainty.report(space, manifest, plan, [canonical_shard], receipt,
                                      replicates=sampling['replicates'], seed=sampling['seed'],
                                      confidence=sampling['confidence'], prefixes=sampling['prefix_counts'])
        dr.require(dr.canonical(replayed) == dr.canonical(sampling),
                   'sampling report does not match recomputed evidence')
        dr.require(replayed['audit_sha256'] == checked['audit_sha256'], 'sampling audit identity mismatch')
    method = manifest['method']
    names = manifest['parameters']
    params = reference.parameter_space(space, names)
    keys = ('first', 'total', 'variance') if method == 'sobol' else ('mean', 'mean_absolute', 'standard_deviation')
    outputs = []
    for i, (raw, audited) in enumerate(zip(receipt['sensitivity']['outputs'], checked['outputs'])):
        sample = replayed['outputs'][i] if replayed is not None else None
        series = []
        for key in keys:
            scalar = key == 'variance'
            parameter_names = [None] if scalar else names
            ref = [audited['reference'][key]] if scalar else audited['reference'][key]
            native = [raw['indices'][key]] if scalar else raw['indices'][key]
            estimate = None if sample is None else sample['estimate'][key]
            intervals = None if sample is None or sample['intervals'] is None else sample['intervals'][key]
            values = []
            for j, name in enumerate(parameter_names):
                values.append({'parameter': name, 'reference': ref[j], 'native': native[j],
                               'sampling_estimate': None if estimate is None else (estimate if scalar else estimate[j]),
                               'interval': None if intervals is None else (intervals if scalar else intervals[j])})
            unit = '(' + raw['unit'] + ')^2' if scalar else ('1' if method == 'sobol' else raw['unit'])
            series.append({'statistic': key, 'unit': unit, 'values': values})
        outputs.append({'name': raw['name'], 'response_unit': raw['unit'],
                        'max_scaled_audit_difference': audited['max_scaled_difference'],
                        'interval_status': 'not_requested' if sample is None else sample['interval_status'],
                        'valid_replicates': None if sample is None else sample['valid_replicates'],
                        'invalid_replicates': None if sample is None else sample['invalid_replicates'],
                        'prefixes': [] if sample is None else sample['prefixes'], 'series': series})
    source = {key: checked[key] for key in ('design_sha256', 'collection_sha256', 'evaluation_sha256',
                                           'responses_sha256', 'delivery_sha256', 'audit_sha256')}
    source.update(space_sha256=manifest['space_sha256'], cli_sha256=manifest['cli_sha256'],
                  sampling_sha256=None if replayed is None else replayed['sampling_sha256'])
    controls = None if replayed is None else {key: replayed[key] for key in (
        'replicates', 'seed', 'confidence', 'prefix_counts', 'work_units', 'resampling_unit', 'rng', 'percentile')}
    body = {'schema': SCHEMA, 'qualification': 'independent_numerical_audit_of_supplied_responses_only',
            'source': source, 'design': {'method': method, 'base_count': manifest['count'],
                                        'row_count': checked['row_count'], 'seed': manifest['seed'],
                                        'levels': manifest['levels']},
            'parameters': [{'name': n, 'lower': lo, 'upper': hi, 'scale': scale} for n, lo, hi, scale in params],
            'index_coordinate_system': 'normalized_parameter' if method == 'morris' else 'variance_fraction',
            'sampling': controls, 'outputs': outputs,
            'scope': 'finite-sample statistical estimates; no clipping, physical-model uncertainty, '
                     'convergence certificate or authenticated execution claim'}
    return dict(body, view_sha256=dr.digest(dr.canonical(body)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('build', 'verify'):
        cmd = sub.add_parser(name)
        for key in ('space', 'manifest', 'plan', 'receipt', 'view'):
            cmd.add_argument('--' + key, type=Path, required=True)
        cmd.add_argument('--sampling', type=Path)
        cmd.add_argument('--shard', type=Path, action='append', default=[])
        cmd.add_argument('--shards-dir', type=Path)
    a = parser.parse_args()
    try:
        paths = delivery.shard_paths(a.shard, a.shards_dir)
        inputs = [a.space, a.manifest, a.plan, a.receipt, *paths]
        if a.sampling is not None:
            inputs.append(a.sampling)
        out = a.view.resolve()
        dr.require(all(out != p.resolve() for p in inputs), 'view aliases input')
        if a.shards_dir is not None:
            dr.require(a.shards_dir.resolve() not in (out, *out.parents), 'view inside shards directory')
        sample = None if a.sampling is None else collection.read_json(a.sampling)
        dr.require(a.sampling is None or isinstance(sample, dict), 'invalid sampling report')
        result = build(dr.bounded_read(a.space), collection.read_json(a.manifest), collection.read_json(a.plan),
                       collection.read_shards(paths), collection.read_json(a.receipt), sample)
        if a.command == 'build':
            dr.atomic_json(a.view, result)
        else:
            dr.require(dr.canonical(collection.read_json(a.view)) == dr.canonical(result),
                       'view does not match recomputed audited evidence')
        print(result['view_sha256'])
    except (ValueError, OSError, OverflowError, RecursionError, DecimalException) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
