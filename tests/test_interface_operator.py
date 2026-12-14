import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from interface_operator import ReducedInterfaceOperator


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


class ReducedOperatorTest(unittest.TestCase):
    def setUp(self):
        self.rq = [[2.,1.,0.,0.],[0.,3.,0.,0.],[-1.,0.,1.,1.],[0.,-2.,0.,2.]]
        self.rp = [[-3.,0.],[0.,-1.],[0.,-2.],[1.,0.]]
        self.yq = [[1.,0.,0.,0.],[0.,0.,1.,2.],[0.,-3.,0.,0.]]
        self.yp = [[0.,1.],[0.,0.],[1.,0.]]
        self.op = ReducedInterfaceOperator(self.rq, self.rp, self.yq, self.yp, width=2)
        # Independent hand-derived recurrence, not reduced_derivatives().
        self.j = [[1.5,5./6.],[1.,13./6.],[1.,-1.]]

    def check_vector(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=13)

    def test_actions(self):
        v, w = [0.7,-1.2], [1.1,0.4,-0.9]
        jv, dq, err = self.op.tangent(v)
        self.check_vector(jv, [dot(row,v) for row in self.j])
        self.check_vector([dot(a,dq)+dot(b,v) for a,b in zip(self.rq,self.rp)], [0.]*4)
        jt, _, rev = self.op.transpose(w)
        self.check_vector(jt, [dot(c,w) for c in zip(*self.j)])
        self.assertAlmostEqual(dot(jv,w), dot(v,jt), places=13)
        self.assertLess(max(err,rev), 1e-13)

    def test_normal_action(self):
        v, u = [0.7,-1.2], [-0.4,0.9]
        prior, damping = [0.2,3.], 0.1
        hv, err = self.op.gauss_newton(v,prior,damping)
        hu, _ = self.op.gauss_newton(u,prior,damping)
        jv = [dot(row,v) for row in self.j]
        self.check_vector(hv, [dot(c,jv)+(p+damping)*x for c,p,x in zip(zip(*self.j),prior,v)])
        self.assertAlmostEqual(dot(u,hv), dot(v,hu), places=13)
        self.assertAlmostEqual(dot(v,hv), dot(jv,jv)+sum((p+damping)*x*x for p,x in zip(prior,v)), places=13)
        self.assertLess(err,1e-13)
        self.check_vector(self.op.gauss_newton([0.,0.])[0], [0.,0.])

    def test_snapshot_and_guards(self):
        expected = self.op.tangent([1.,0.])[0]
        self.rq[0][0] = 0.
        self.rp[0][0] = 999.
        self.check_vector(self.op.tangent([1.,0.])[0], expected)
        for v in ([1.], [1.,float("nan")]):
            with self.assertRaises(ValueError): self.op.tangent(v)
        with self.assertRaises(ValueError): self.op.transpose([1.])
        with self.assertRaises(ValueError): self.op.gauss_newton([1.,2.], [-1.,0.])
        with self.assertRaises(ValueError): self.op.gauss_newton([1.,2.], damping=float("inf"))
        with self.assertRaises(ValueError):
            ReducedInterfaceOperator([[1.,0.1],[0.,1.]], [[1.],[1.]], [[1.,0.]], [[0.]], width=1)
        with self.assertRaises(ArithmeticError):
            ReducedInterfaceOperator([[1.,1.],[1.,1.]], [[1.],[1.]], [[1.,0.]], [[0.]], width=2)

    def test_rank_deficiency_without_prior(self):
        op = ReducedInterfaceOperator([[1.]], [[-1.,-1.]], [[1.]], [[0.,0.]], width=1)
        self.check_vector(op.gauss_newton([1.,-1.])[0], [0.,0.])
        self.check_vector(op.gauss_newton([1.,-1.], damping=0.5)[0], [0.5,-0.5])


if __name__ == "__main__":
    unittest.main()
