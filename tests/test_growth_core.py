import copy
import unittest

from sensitivity_growth import counts, nested_mapping, rebind_rows


def sobol(a, b):
    return a + b + [[y[0], x[1]] for x, y in zip(a, b)] + [[x[0], y[1]] for x, y in zip(a, b)]


class GrowthCore(unittest.TestCase):
    def setUp(self):
        self.a = [[0, 0], [1, 1], [.25, .75]]
        self.b = [[1, 1], [0, 0], [.75, .25]]
        self.old = sobol(self.a[:2], self.b[:2])
        self.new = sobol(self.a, self.b)

    def test_sobol_block_mapping(self):
        self.assertEqual(nested_mapping('sobol', 2, 2, 3, self.old, self.new),
                         [0, 1, 3, 4, 6, 7, 9, 10])
        self.assertEqual(counts('sobol', 2, 2, 3, 2, 4), (8, 12))

    def test_morris_prefix(self):
        old = [[0, 0], [2, 0], [2, 2], [3, 3], [1, 3], [1, 1]]
        new = old + [[0, 1], [2, 1], [2, 3]]
        self.assertEqual(nested_mapping('morris', 2, 2, 3, old, new), list(range(6)))

    def test_repeated_points_still_have_distinct_ids(self):
        m = nested_mapping('sobol', 2, 2, 3, self.old, self.new)
        old_ids = [f'old{i}' for i in range(8)]
        new_ids = [f'new{i}' for i in range(12)]
        rows = [{'id': key, 'values': [i, -i]} for i, key in enumerate(old_ids)]
        result = rebind_rows(old_ids, new_ids, m, rows, 2)
        self.assertEqual([r['id'] for r in result], [new_ids[i] for i in m])
        self.assertEqual([r['values'] for r in result], [r['values'] for r in rows])
        result[0]['values'][0] = 999
        self.assertEqual(rows[0]['values'], [0, 0])
        with self.assertRaisesRegex(ValueError, 'ordered'):
            rebind_rows(old_ids, new_ids, m, list(reversed(rows)), 2)
        with self.assertRaisesRegex(ValueError, 'mapping'):
            rebind_rows(old_ids, new_ids, [0] * 8, rows, 2)

    def test_non_nested_and_malformed_design(self):
        changed = copy.deepcopy(self.new)
        changed[3][0] = .9
        with self.assertRaisesRegex(ValueError, 'nested'):
            nested_mapping('sobol', 2, 2, 3, self.old, changed)
        changed[3][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            nested_mapping('sobol', 2, 2, 3, self.old, changed)
        with self.assertRaisesRegex(ValueError, 'count'):
            nested_mapping('sobol', 2, 2, 3, self.old, self.new[:-1])

    def test_budget(self):
        with self.assertRaisesRegex(ValueError, 'budget'):
            counts('sobol', 2, 2, 3, 2, 3)
        with self.assertRaisesRegex(ValueError, 'limits'):
            counts('sobol', 256, 2, 1000, 2, 100000)
        for before, after in [(2, 2), (3, 2), (True, 3)]:
            with self.assertRaisesRegex(ValueError, 'controls'):
                counts('sobol', 2, before, after, 2, 20)


if __name__ == '__main__':
    unittest.main()
