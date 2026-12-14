"""Reconstruct archived native exchange/ledger conservation without a solver."""
import csv
from collections import defaultdict
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(row, names):
    values = [float(row[name]) for name in names]
    require(all(math.isfinite(x) for x in values), 'nonfinite native ledger')
    return values


def rows(folder, name):
    with (folder / name).open(newline='', encoding='utf-8') as stream:
        data = list(csv.DictReader(stream))
    require(bool(data), 'empty native evidence: ' + name)
    return data


def audit(folder, expected_end=None):
    folder = Path(folder)
    exchanges = rows(folder, 'exchanges.csv')
    ledger = rows(folder, 'ledger.csv')
    interfaces = rows(folder, 'interfaces.csv')
    fields = rows(folder, 'fields.csv')
    by_domain, by_junction = defaultdict(list), defaultdict(list)
    seen, times = set(), {}
    for row in exchanges:
        t0, t1, volume = finite(row, ('t0_s', 't1_s', 'inward_volume_m3'))
        require(t1 > t0 >= 0, 'invalid exchange time window')
        key = (t1, row['domain'], row['port'])
        require(key not in seen, 'duplicate native exchange')
        seen.add(key)
        require(times.setdefault(t1, t0) == t0, 'inconsistent native time window')
        by_domain[t0, t1, row['domain']].append(volume)
        by_junction[t1, row['junction']].append(volume)
    ordered = sorted(times)
    require(ordered and abs(times[ordered[0]]) <= 1e-13, 'missing initial native window')
    require(all(abs(times[b] - a) <= 1e-13 for a, b in zip(ordered, ordered[1:])),
            'gap or overlap in native time windows')
    if expected_end is not None:
        require(math.isclose(ordered[-1], expected_end, rel_tol=0, abs_tol=1e-13),
                'incomplete native time horizon')
    seen, inventory, global_terms = set(), [], []
    for row in ledger:
        t0, t1, dv, q, other, reported = finite(row, ('t0_s', 't1_s', 'delta_storage_m3',
            'port_inward_m3', 'other_inward_m3', 'residual_m3'))
        key = (t0, t1, row['domain'])
        require(key in by_domain and key not in seen, 'missing or duplicate native domain balance')
        seen.add(key)
        reconstructed = math.fsum(by_domain[key])
        error = abs(dv - reconstructed - other)
        require(abs(reconstructed-q) < 1e-16 and abs((dv-q-other)-reported) < 1e-16 and error < 1e-11,
                'native inventory conservation failed')
        inventory.append(error)
        global_terms.append(dv-other)
    require(seen == set(by_domain), 'incomplete native domain ledger')
    seen, junction = set(), []
    for row in interfaces:
        time, reported = finite(row, ('time_s', 'residual_m3'))
        key = (time, row['junction'])
        require(key in by_junction and key not in seen, 'missing or duplicate native junction balance')
        seen.add(key)
        reconstructed = math.fsum(by_junction[key])
        require(abs(reconstructed-reported) < 1e-16 and abs(reconstructed) < 1e-11,
                'native junction conservation failed')
        junction.append(abs(reconstructed))
    require(seen == set(by_junction), 'incomplete native junction ledger')
    global_balance = math.fsum(global_terms)
    require(abs(global_balance) <= (len(ledger)+len(interfaces))*1e-11,
            'native global conservation failed')
    max_flow = 0.
    for row in fields:
        x, area, flow, _ = finite(row, ('x_m', 'area_m2', 'flow_m3_s', 'pressure_pa'))
        require(x > 0 and area > 0, 'nonphysical native cell')
        max_flow = max(max_flow, abs(flow))
    require(max_flow > 1e-12, 'native field flow missing')
    done = json.loads((folder/'complete.json').read_text(encoding='utf-8'))
    require(done['status'] == 'completed', 'native execution incomplete')
    return {'max_inventory_m3': max(inventory), 'max_junction_m3': max(junction),
            'max_flow_m3_s': max_flow, 'global_budget_m3': global_balance}
