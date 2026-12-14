import unittest

from sensitivity_multifidelity import analyze, budget, corrected, indices
from decimal import Decimal as D


def blocks(a,b):
    return a+b+[[y[0],x[1]] for x,y in zip(a,b)]+[[x[0],y[1]] for x,y in zip(a,b)]


def table(points, scale=1., shift=0.):
    return [[scale*(x+2*y)+shift, scale*(3*x-y)+shift] for x,y in points]


class MultiFidelityCore(unittest.TestCase):
    def setUp(self):
        a,b=[[0,0],[1,1],[.25,.75],[.5,.5]],[[1,1],[0,0],[.75,.25],[.25,.75]]
        self.low=table(blocks(a,b))
        self.paired=blocks(a[:2],b[:2])

    def test_translation_correction(self):
        result=analyze(self.low,table(self.paired,shift=7.),4,2,2)
        for row in result:
            self.assertEqual(row['high_corrected'],row['low_full'])
            self.assertEqual(row['paired_response_bias'],7.)
            self.assertEqual(row['paired_response_rmse'],7.)
            self.assertEqual(row['paired_response_max_abs'],7.)
        self.assertAlmostEqual(result[0]['high_observed']['estimate']['first'][0],1/9)
        self.assertEqual(result[1]['high_observed']['estimate']['first'][1],-3.5)

    def test_full_pairing_is_high(self):
        high=[[3*x+1,2*y-1] for x,y in self.low]
        for row in analyze(self.low,high,4,4,2):
            self.assertEqual(row['high_corrected'],row['high_observed'])

    def test_invalid_correction_not_clipped(self):
        x=corrected((D(2),[D(1)],[D(1)]),(D(3),[D(3)],[D(3)]),(D(4),[D(1)],[D(1)]))
        self.assertEqual(indices(x),{'estimate':None,'reason':'negative_squared_difference_moment'})
        x=corrected((D(2),[D(1)],[D(1)]),(D(3),[D(1)],[D(1)]),(D(1),[D(1)],[D(1)]))
        self.assertEqual(indices(x),{'estimate':None,'reason':'nonpositive_variance'})
        # Exercise actual paired rows whose low matched variance exceeds full variance.
        a,b=[[0],[1],[.5],[.5]],[[1],[0],[.5],[.5]]
        p=a+b+b
        hp=a[:2]+b[:2]+b[:2]
        r=analyze(p,[[.1*x[0]] for x in hp],4,2,1)[0]
        self.assertIsNotNone(r['high_observed']['estimate'])
        self.assertEqual(r['high_corrected']['reason'],'nonpositive_variance')

    def test_budget_whole_blocks(self):
        b=budget(64,16,2,100,3,90)
        self.assertEqual((b['affordable_high_count'],b['additional_high_rows'],b['estimated_additional_cost']),(23,28,84))
        self.assertEqual(budget(64,16,2,3,1,100)['status'],'budget_exhausted')
        self.assertEqual(budget(64,64,2,100,3,90)['status'],'all_low_blocks_paired')
        self.assertEqual(budget(64,63,2,100,3,90)['additional_high_rows'],4)

    def test_invalid_shapes_controls(self):
        for args in [(64,16,2,100,0,90),(64,16,2,True,3,90),(16,64,2,100,3,90)]:
            with self.assertRaises(ValueError): budget(*args)
        with self.assertRaises(ValueError): analyze(self.low,table(self.paired)[:-1],4,2,2)
        bad=table(self.paired);bad[0][0]=float('nan')
        with self.assertRaises(ValueError): analyze(self.low,bad,4,2,2)


if __name__=='__main__': unittest.main()
