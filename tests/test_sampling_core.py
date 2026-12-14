import math
import unittest
from sensitivity_sampling import analyze, SplitMix64

SPACE=b'x 0 1 linear\ny 0 1 linear\n'
SOBOL=[[0,0],[1,1],[1,1],[0,0],[1,0],[0,1],[0,1],[1,0]]

class Core(unittest.TestCase):
    def test_paired_sobol(self):
        table=[[x+2*y,3*x-y] for x,y in SOBOL]
        a=analyze(SPACE,'sobol',2,None,['x','y'],SOBOL,table,replicates=100,seed=42)
        self.assertEqual(a,analyze(SPACE,'sobol',2,None,['x','y'],SOBOL,table,replicates=100,seed=42))
        self.assertEqual(a['resampling_unit'],'paired_base_row')
        o=a['outputs'][0]
        self.assertEqual(o['estimate']['total'],[2/9,8/9])
        self.assertEqual(o['intervals']['total'],[[2/9,2/9],[8/9,8/9]])
        self.assertEqual(a['outputs'][1]['intervals']['first'][1],[-3.5,-3.5])
        self.assertEqual(o['interval_status'],'exploratory_small_sample')

    def test_morris(self):
        q=[[0,0],[2/3,0],[2/3,2/3],[1,1],[1,1/3],[1/3,1/3]]
        pts=[[1000**x,-1+3*y] for x,y in q]
        a=analyze(b'x 1 1000 log\ny -1 2 linear\n','morris',2,4,['x','y'],pts,
                  [[2*x-3*y,x*y] for x,y in q],replicates=200,seed=7)
        for got,truth in zip(a['outputs'][0]['estimate']['mean'],[2,-3]):
            self.assertAlmostEqual(got,truth,places=12)
        for got,truth in zip(a['outputs'][1]['intervals']['mean'],[[0,1/3],[2/3,1]]):
            for x,y in zip(got,truth): self.assertAlmostEqual(x,y,places=12)
        for x in a['outputs'][1]['estimate']['standard_deviation']:
            self.assertAlmostEqual(x,math.sqrt(2)/6,places=12)

    def test_degenerate_and_prefix(self):
        pts=[[0],[0],[0],[1],[0],[0],[1],[0],[0],[0],[1],[0]]
        a=analyze(b'x 0 1 linear\n','sobol',4,None,['x'],pts,pts,replicates=200,seed=7,prefixes=[2,3,4])
        o=a['outputs'][0]
        self.assertGreater(o['invalid_replicates'],0)
        self.assertIsNone(o['intervals'])
        self.assertIsNone(o['prefixes'][0]['estimate'])
        self.assertIsNone(o['prefixes'][1]['max_scaled_change'])
        self.assertIsNotNone(o['prefixes'][2]['max_scaled_change'])
        self.assertEqual(o['interval_status'],'unavailable_degenerate_resamples')

    def test_controls(self):
        table=[[x+2*y] for x,y in SOBOL]
        for kwargs in [{'replicates':99},{'seed':-1},{'confidence':1},{'prefixes':[2,2]}]:
            with self.assertRaises(ValueError):
                analyze(SPACE,'sobol',2,None,['x','y'],SOBOL,table,**kwargs)
        with self.assertRaisesRegex(ValueError,'budget'):
            analyze(SPACE,'sobol',100000,None,['x','y'],SOBOL,table,replicates=2000)

    def test_shared_draw(self):
        r=SplitMix64(0)
        self.assertEqual([r.index(10) for _ in range(5)],[5,0,9,4,7])

if __name__=='__main__': unittest.main()
