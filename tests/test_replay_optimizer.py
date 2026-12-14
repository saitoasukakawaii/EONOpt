import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from calibration import calibrate
from replay_sensitivity import columns_from_replay


def pressure(p):
    return [2*p[0]+p[1],p[0]+3.5*p[1]]


def replay(p,q,purpose):
    return [q[0]+p[0],q[1]-p[1],p[0]+p[1],
            1e-6*(q[0]-2*p[0]-p[1]),
            1e-6*(q[1]-.5*q[0]-3*p[1])]


def coupled(p):
    return replay(p,pressure(p),"coupled")[:3]


class ReplayOptimizerTest(unittest.TestCase):
    def test_causal_replay_provider_and_bounded_optimizer(self):
        truth=[1.25,.35];lo=[0.,0.];hi=[3.,1.]
        target=coupled(truth)
        def residual(p):
            return [a-b for a,b in zip(coupled(p),target)]
        seen=[]
        def provider(p,r):
            out=columns_from_replay(p,pressure(p),coupled(p),[1.]*3,lo,hi,
                replay,parameter_step=1e-4,pressure_step=1e-3,
                residual_scale=1e-6,block_width=1,weights=r)
            expected=[[3.,1.],[1.,2.5],[1.,1.]]
            for a,b in zip(out["jacobian"],expected):
                for v,w in zip(a,b):self.assertAlmostEqual(v,w,places=9)
            self.assertLess(out["dot_error"],1e-10)
            seen.append(out["replay_calls"])
            return [list(c) for c in zip(*out["jacobian"])]
        # The first control is exactly at its lower bound: the partial
        # provider reuses the accepted base for one-sided differences.
        result=calibrate(residual,[0.,.9],lo,hi,budget=20,tolerance=1e-9,
            max_iterations=10,min_unit_step=0.,jacobian=provider,jacobian_budget=10)
        self.assertEqual(result["reason"],"converged")
        for a,b in zip(result["parameters"],truth):self.assertAlmostEqual(a,b,places=8)
        self.assertEqual(result["jacobian_evaluations"],len(seen))
        self.assertEqual(seen[0],8) # one base, four pressure, three parameter calls
        self.assertTrue(all(n<=9 for n in seen))
        self.assertLess(result["objective"],1e-16)

    def test_provider_and_budget_guards(self):
        args=(lambda p:[p[0]-1.],[.2],[0.],[2.])
        with self.assertRaises(ValueError):
            calibrate(*args,jacobian=lambda x,r:[[1.]])
        with self.assertRaises(ValueError):
            calibrate(*args,jacobian=lambda x,r:[[float("nan")]],jacobian_budget=2)
        with self.assertRaises(ValueError):
            calibrate(*args,jacobian=lambda x,r:[[1.,2.]],jacobian_budget=2)
        result=calibrate(*args,jacobian=lambda x,r:[[1.]],jacobian_budget=1,
                         tolerance=1e-12,min_unit_step=0.)
        self.assertEqual(result["reason"],"jacobian_limit")
        self.assertEqual(result["jacobian_evaluations"],1)
        with self.assertRaises(ValueError):
            columns_from_replay([1.,.4],pressure([1.,.4]),[0.]*3,[1.]*3,
                [0.,0.],[2.,1.],replay,parameter_step=1e-4,pressure_step=.001,
                residual_scale=1e-6,block_width=1,weights=[1.]*3)


if __name__=="__main__":
    unittest.main()
