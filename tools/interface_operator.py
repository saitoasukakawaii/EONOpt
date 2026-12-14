"""Reduced Jacobian actions for fixed accepted coupling histories.

Inputs are the partial blocks of the residual and whitened observations.
No reduced Jacobian is assembled by this operator. Partial blocks remain
explicit; this is not a native matrix-free PDE/history implementation.
"""
import math
from interface_adjoint import _check, _matrix, _dot, _transpose, causal_solve


def _vector(v, size, name):
    v = tuple(v)
    _check(len(v) == size and all(math.isfinite(x) for x in v), name)
    return v


class ReducedInterfaceOperator:
    """Snapshot the partials; each Jv/J^T w requires one pressure solve."""

    def __init__(self, rq, rp, yq, yp, width=3):
        self.n, self.m = len(rq), len(yq)
        _check(self.n > 0 and self.m > 0 and len(rp) == self.n
               and len(rp[0]) > 0, "empty derivative blocks")
        self.d = len(rp[0])
        _matrix(rq, self.n, self.n)
        _matrix(rp, self.n, self.d)
        _matrix(yq, self.m, self.n)
        _matrix(yp, self.m, self.d)
        self._rq, self._rp, self._yq, self._yp = (
            tuple(tuple(row) for row in a) for a in (rq, rp, yq, yp))
        self.width = width
        # Validate causal layout and every diagonal block before any action.
        causal_solve(self._rq, [0.]*self.n, width)
        self._rpt = _transpose(self._rp)
        self._yqt = _transpose(self._yq)
        self._ypt = _transpose(self._yp)

    def tangent(self, direction):
        v = _vector(direction, self.d, "invalid parameter direction")
        dq, err = causal_solve(self._rq, [-_dot(row, v) for row in self._rp], self.width)
        dy = [_dot(a, v)+_dot(b, dq) for a, b in zip(self._yp, self._yq)]
        _vector(dy, self.m, "nonfinite reduced tangent")
        return dy, dq, err

    def transpose(self, cotangent):
        w = _vector(cotangent, self.m, "invalid observation cotangent")
        lam, err = causal_solve(self._rq, [_dot(c, w) for c in self._yqt],
                                self.width, transpose=True)
        g = [_dot(c, w)-_dot(r, lam) for c, r in zip(self._ypt, self._rpt)]
        _vector(g, self.d, "nonfinite reduced transpose")
        return g, lam, err

    def gauss_newton(self, direction, prior_diagonal=None, damping=0.):
        """(J^T J + diag(prior) + damping I)v, not the exact Hessian."""
        v = _vector(direction, self.d, "invalid parameter direction")
        prior = _vector([0.]*self.d if prior_diagonal is None else prior_diagonal,
                        self.d, "invalid prior diagonal")
        _check(all(x >= 0 for x in prior) and math.isfinite(damping) and damping >= 0,
               "negative or nonfinite regularization")
        dy, _, fwd = self.tangent(v)
        g, _, rev = self.transpose(dy)
        out = [a+(b+damping)*x for a, b, x in zip(g, prior, v)]
        _vector(out, self.d, "nonfinite Gauss-Newton action")
        return out, max(fwd, rev)
