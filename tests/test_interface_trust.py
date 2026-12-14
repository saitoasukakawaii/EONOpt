import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from interface_trust import bounded_step, calibrate_interface, dot, norm


class LinearAction:
    def __init__(self,j):
        self.j=j
        self.m,self.d=len(j),len(j[0])
    def tangent(self,v):
        return [dot(row,v) for row in self.j],None,0.
    def transpose(self,w):
        return [dot(col,w) for col in zip(*self.j)],None,0.
    def gauss_newton(self,v):
        return self.transpose(self.tangent(v)[0])[0],0.


class InterfaceTrustTest(unittest.TestCase):
    def test_interior_prior_whitened(self):
        # J = [[2,1],[1,3]], observation target [4,5], prior mean [0,0],
        # sd [2,0.5]. Physical normal equations: [[5.25,5],[5,14]]p=[13,19].
        op=LinearAction([[2.,1.],[1.,3.]])
        def model(p):
            return [a-b for a,b in zip(op.tangent(p)[0],[4.,5.])],op
        out=calibrate_interface(model,[0.,0.],[-5.,-5.],[5.,5.],[0.,0.],[2.,.5],cg_rtol=1e-12)
        expected=[87./48.5,34.75/48.5]
        self.assertEqual(out["reason"],"stationary")
        for a,b in zip(out["parameters"],expected): self.assertAlmostEqual(a,b,places=7)
        self.assertLessEqual(out["projected_gradient"],1e-7)
        self.assertEqual(out["evaluations"],1+out["accepted"]+sum(t["ratio"] is not None and not t["accepted"] for t in out["trace"]))
        self.assertTrue(all(t["prediction"]>0 for t in out["trace"] if t["accepted"]))

    def test_box_active_fixed_and_release(self):
        op=LinearAction([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        def model(p): return [p[0]-8,p[1]-2,p[2]-9],op
        out=calibrate_interface(model,[0.,0.,.5],[0.,0.,.5],[1.,4.,.5],
                                [0.,0.,0.],[1.,1.,1.],cg_rtol=1e-12)
        self.assertEqual(out["reason"],"stationary")
        self.assertAlmostEqual(out["parameters"][0],1.,places=12)
        self.assertAlmostEqual(out["parameters"][1],1.,places=7)
        self.assertEqual(out["parameters"][2],.5)
        self.assertTrue(any(t["active"]>=2 for t in out["trace"]))

    def test_truncated_cg_and_curvature(self):
        a=bounded_step([0.,0.],[-3.,-4.],lambda v:[2*x for x in v],[-9.]*2,[9.]*2,.25)
        self.assertEqual(a["cg_reason"],"trust_boundary")
        self.assertAlmostEqual(norm(a["step"]),.25,places=14)
        self.assertGreater(a["prediction"],0)
        b=bounded_step([0.],[-1.],lambda v:[-v[0]],[-3.],[3.],.5)
        self.assertEqual(b["cg_reason"],"negative_curvature")
        self.assertAlmostEqual(b["step"][0],.5,places=14)
        c=bounded_step([0.],[-1.],lambda v:[v[0]],[-1.],[.01],1.)
        self.assertAlmostEqual(c["prediction"],.01-.5*.01**2,places=14)

    def test_nonlinear_rejection_and_budgets(self):
        # Nonlinear residual x^2-4: small initial x and large trust radius
        # produce an overoptimistic first GN step, requiring radius contraction.
        def model(p): return [p[0]**2-4.],LinearAction([[2*p[0]]])
        kw=dict(initial=[.2],lower=[0.],upper=[20.],prior_mean=[0.],prior_sd=[100.],radius=1.,max_radius=1.,cg_rtol=1e-12)
        out=calibrate_interface(model,**kw)
        self.assertGreater(out["rejected"],0)
        self.assertEqual(out["reason"],"stationary")
        self.assertAlmostEqual(out["parameters"][0],math.sqrt(4.-.00005),places=6)
        limited=calibrate_interface(model,**kw,max_evaluations=1)
        self.assertEqual((limited["reason"],limited["evaluations"],limited["actions"]),("evaluation_limit",1,0))
        limited=calibrate_interface(model,**kw,max_actions=1)
        self.assertEqual((limited["reason"],limited["actions"],limited["evaluations"]),("action_limit",1,1))

    def test_invalid_inputs(self):
        op=LinearAction([[1.]])
        def model(p): return p,op
        with self.assertRaises(ValueError): calibrate_interface(model,[0.],[-1.],[1.],[0.],[0.])
        with self.assertRaises(ValueError): calibrate_interface(lambda p:([float('nan')],op),[0.],[-1.],[1.],[0.],[1.])
        with self.assertRaises(ValueError): bounded_step([2.],[1.],lambda v:v,[-1.],[1.],1.)
        with self.assertRaises(ValueError): bounded_step([0.],[1.],lambda v:[float('inf')],[-1.],[1.],1.)


if __name__=="__main__": unittest.main()
