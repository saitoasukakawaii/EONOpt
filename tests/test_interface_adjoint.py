import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from interface_adjoint import causal_solve, reduced_derivatives


class ReducedInterfaceTest(unittest.TestCase):
    def test_two_window_exact_reference(self):
        # Analytic recurrence:
        # 2q0+q1=3p0, 3q1=p1;
        # q2+q3=q0+2p1, 2q3=2q1-p0.
        # Observe q0+p1, q2+2q3, p0-3q1.
        rq=[[2.,1.,0.,0.],[0.,3.,0.,0.],[-1.,0.,1.,1.],[0.,-2.,0.,2.]]
        rp=[[-3.,0.],[0.,-1.],[0.,-2.],[1.,0.]]
        yq=[[1.,0.,0.,0.],[0.,0.,1.,2.],[0.,-3.,0.,0.]]
        yp=[[0.,1.],[0.,0.],[1.,0.]]
        weights=[.7,-.2,1.3]
        expected=[[1.5,5./6.],[1.,13./6.],[1.,-1.]]
        got=reduced_derivatives(rq,rp,yq,yp,weights,width=2)
        for a,b in zip(got["jacobian"],expected):
            for x,y in zip(a,b):
                self.assertAlmostEqual(x,y,places=14)
        for i,v in enumerate(got["gradient"]):
            self.assertAlmostEqual(v,math.fsum(w*r[i] for w,r in zip(weights,expected)),places=14)
        self.assertLess(got["dot_error"],1e-14)
        self.assertLess(got["tangent_residual"],1e-14)
        self.assertLess(got["transpose_residual"],1e-14)
        q=[1.,2.,3.,4.]
        rhs=[sum(v*x for v,x in zip(row,q)) for row in rq]
        self.assertEqual(causal_solve(rq,rhs,2)[0],q)

    def test_guards(self):
        with self.assertRaises(ValueError):
            causal_solve([[1.,.1],[0.,1.]],[1.,1.],1)
        with self.assertRaises(ValueError):
            causal_solve([[float("nan")]],[1.],1)
        with self.assertRaises(ValueError):
            causal_solve([[1.,0.],[0.,1.]],[1.],1)
        with self.assertRaises(ValueError):
            reduced_derivatives([[1.]],[[1.]],[[1.]],[[1.]],[],width=1)
        with self.assertRaises(ArithmeticError):
            causal_solve([[1.,1.],[1.,1.]],[1.,1.],2)


if __name__=="__main__":
    unittest.main()
