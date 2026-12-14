"""Checked nested design growth; no native or physical solver calls."""
import json
import math

MAX_ROWS = 100_000
MAX_CELLS = 1_000_000
MAX_DIM = 256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False)


def counts(method, dimension, before, after, outputs, max_new_rows):
    require(method in ('sobol', 'morris'), 'unknown growth method')
    require(type(dimension) is int and 1 <= dimension <= MAX_DIM and
            type(outputs) is int and 1 <= outputs <= MAX_DIM and
            type(before) is int and type(after) is int and 2 <= before < after and
            type(max_new_rows) is int and 1 <= max_new_rows <= MAX_ROWS,
            'invalid growth controls')
    block = dimension + (2 if method == 'sobol' else 1)
    old_rows, new_rows = before * block, after * block
    require(new_rows <= MAX_ROWS and new_rows * max(dimension, outputs) <= MAX_CELLS,
            'expanded design exceeds row/cell limits')
    require(new_rows - old_rows <= max_new_rows, 'new row budget exceeded')
    return old_rows, new_rows


def nested_mapping(method, dimension, before, after, old_points, new_points):
    old_rows, new_rows = counts(method, dimension, before, after, 1, MAX_ROWS)
    require(isinstance(old_points, list) and len(old_points) == old_rows and
            isinstance(new_points, list) and len(new_points) == new_rows,
            'design point count mismatch')
    for points in (old_points, new_points):
        require(all(isinstance(p, list) and len(p) == dimension and
                    all(type(x) in (int, float) and math.isfinite(x) for x in p)
                    for p in points), 'invalid design coordinates')
    if method == 'morris':
        mapping = list(range(old_rows))
    else:
        mapping = [block * after + i for block in range(dimension + 2)
                   for i in range(before)]
    for i, j in enumerate(mapping):
        require(canonical(old_points[i]) == canonical(new_points[j]),
                'expanded design is not the exact nested design')
    return mapping


def rebind_rows(old_ids, new_ids, mapping, rows, width):
    require(type(width) is int and 1 <= width <= MAX_DIM and
            len(old_ids) == len(mapping) == len(rows) and
            len(set(old_ids)) == len(old_ids) and len(set(new_ids)) == len(new_ids) and
            len(set(mapping)) == len(mapping) and mapping == sorted(mapping) and
            all(type(i) is int and 0 <= i < len(new_ids) for i in mapping),
            'invalid growth row mapping')
    result = []
    for key, i, row in zip(old_ids, mapping, rows):
        require(isinstance(row, dict) and set(row) == {'id', 'values'} and row['id'] == key and
                isinstance(row['values'], list) and len(row['values']) == width and
                all(type(x) in (int, float) and math.isfinite(x) for x in row['values']),
                'invalid ordered source response')
        result.append({'id': new_ids[i], 'values': list(row['values'])})
    return result
