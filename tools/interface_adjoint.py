"""Reduced fixed-schedule coupling-history tangent and transpose solve.

R(q,p)=0 is the vector of signed junction volume balances over accepted
macro windows, Y(q,p) is the observation trajectory. q holds ALL interface
pressures, p holds physical parameters. The caller supplies partial
derivatives at the SAME accepted trajectory. Earlier states are eliminated
by replay; diagonal pressure blocks are small. No native full-field adjoint
or differentiation of an adaptive schedule is implied.
"""
import math
from calibration import solve


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _matrix(a, rows, cols):
    _check(len(a) == rows and all(len(x) == cols for x in a), "matrix dimensions")
    _check(all(math.isfinite(v) for row in a for v in row), "nonfinite derivative matrix")


def _dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def _transpose(a):
    return [list(row) for row in zip(*a)]


def causal_solve(a, b, width, transpose=False, tolerance=1e-10):
    n = len(a)
    _check(type(width) is int and width > 0 and n > 0 and n % width == 0 and n <= 256,
           "invalid causal block layout")
    _matrix(a, n, n)
    _check(len(b) == n and all(math.isfinite(v) for v in b), "invalid causal rhs")
    _check(math.isfinite(tolerance) and 0 < tolerance < 1, "invalid causal tolerance")
    # Future windows may not affect an earlier accepted window. Do not
    # silently discard noncausal entries.
    scale = max(abs(v) for row in a for v in row)
    _check(scale > 0, "zero coupling derivative")
    upper = max((abs(a[i][j]) for i in range(n) for j in range(n)
                 if j//width > i//width), default=0.)
    _check(upper <= tolerance*scale, "noncausal coupling Jacobian")
    m = _transpose(a) if transpose else a
    x = [0.]*n
    starts = list(range(0,n,width))
    if transpose:
        starts.reverse()
    for k in starts:
        ids = range(k,k+width)
        known = range(k+width,n) if transpose else range(k)
        local = [[m[i][j] for j in ids] for i in ids]
        rhs = [b[i]-math.fsum(m[i][j]*x[j] for j in known) for i in ids]
        x[k:k+width] = solve(local,rhs)
    err = max(abs(_dot(row,x)-v) for row,v in zip(m,b))
    denom = max(1e-300,max(abs(v) for v in b),
                max(math.fsum(abs(aij*xj) for aij,xj in zip(row,x)) for row in m))
    _check(math.isfinite(err) and err <= 10*tolerance*denom, "coupling linear residual")
    return x, err/denom


def reduced_derivatives(rq,rp,yq,yp,weights,width=3):
    """Return dY/dp and d(weight^T Y)/dp; exact for the supplied partials."""
    n=len(rq);m=len(yq)
    _check(n and m and len(rp)==n and len(yp)==m and len(rp[0])>0,"empty derivative blocks")
    d=len(rp[0])
    _matrix(rq,n,n);_matrix(rp,n,d);_matrix(yq,m,n);_matrix(yp,m,d)
    _check(len(weights)==m and all(math.isfinite(v) for v in weights),"invalid observation cotangent")
    dq=[];max_residual=0.
    for col in _transpose(rp):
        z,err=causal_solve(rq,[-v for v in col],width)
        dq.append(z);max_residual=max(max_residual,err)
    jacobian=[[yp[i][j]+_dot(yq[i],dq[j]) for j in range(d)] for i in range(m)]
    adjoint,err=causal_solve(rq,[_dot(c,weights) for c in _transpose(yq)],width,transpose=True)
    gradient=[_dot(c,weights)-_dot(r,adjoint) for c,r in zip(_transpose(yp),_transpose(rp))]
    tangent_gradient=[_dot(c,weights) for c in _transpose(jacobian)]
    error=max(abs(a-b) for a,b in zip(gradient,tangent_gradient))
    scale=max(1e-300,max(abs(x) for x in gradient+tangent_gradient),
              max(math.fsum(abs(a*b) for a,b in zip(c,weights)) for c in _transpose(jacobian)))
    _check(math.isfinite(error) and error <= 1e-9*scale,"reduced tangent/transpose mismatch")
    return {"jacobian":jacobian,"pressure_tangent_columns":dq,"adjoint":adjoint,
            "gradient":gradient,"tangent_residual":max_residual,"transpose_residual":err,
            "dot_error":error/scale}
