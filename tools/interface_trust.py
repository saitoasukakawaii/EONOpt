"""Action-only box-constrained Gauss-Newton for reduced interface models.

The linearize callback returns (whitened data residual, ReducedInterfaceOperator
or equivalent tangent/transpose protocol) at the requested physical point.
Prior whitening p = mean + sd*z makes the prior Hessian identity and sets the
trust metric. Each linearization, including rejected trials, counts against the
budget. No native solver, dense Jacobian, or global posterior is implied.
"""
import math


def vector(v, n, name):
    v = list(v)
    if len(v) != n or not all(math.isfinite(a) for a in v):
        raise ValueError(name)
    return v


def dot(a, b):
    s = math.fsum(x*y for x, y in zip(a, b))
    if not math.isfinite(s):
        raise ArithmeticError("nonfinite dot product")
    return s


def norm(a):
    r = math.hypot(*a)
    if not math.isfinite(r):
        raise ArithmeticError("nonfinite norm")
    return r


def clip(x, l, u):
    return min(u, max(l, x))


def projected_gradient(x, g, lo, hi):
    return max(abs(min(v, a-l) if v > 0 else max(v, a-u))
               for a, v, l, u in zip(x, g, lo, hi))


def sphere_edge(s, d, radius):
    dn = norm(d)
    if not dn:
        raise ArithmeticError("zero CG direction")
    z, w = [v/radius for v in s], [v/dn for v in d]
    q = dot(z, w)
    sn = norm(z)
    gap = max(0., (1.-sn)*(1.+sn))
    root = math.hypot(q, math.sqrt(gap))
    t = gap/(root+q) if q > 0 else root-q
    return (radius/dn)*t


def bounded_step(x, gradient, action, lower, upper, radius, *,
                 max_cg=100, cg_rtol=.1):
    """Steihaug CG on the free subspace, projected Cauchy fallback.

    Trust radius is Euclidean in supplied coordinates. Prediction is always
    recomputed after box projection. Action must be a fixed symmetric linear
    operator at this point. This is not an exact box subproblem solver.
    """
    n = len(x)
    if (not n or type(max_cg) is not int or max_cg < 1 or
            not math.isfinite(radius) or radius <= 0 or not 0 < cg_rtol < 1):
        raise ValueError("invalid trust subproblem options")
    x, g, lo, hi = (vector(v, n, "invalid trust vector") for v in
                    (x, gradient, lower, upper))
    if not all(l <= a <= u and math.isfinite(u-l) for a,l,u in zip(x,lo,hi)):
        raise ValueError("infeasible trust point")
    free = [l < u and not (a == l and v > 0 or a == u and v < 0)
            for a,v,l,u in zip(x,g,lo,hi)]
    gfree = [v if f else 0. for v,f in zip(g,free)]
    calls = 0
    def apply(v):
        nonlocal calls
        calls += 1
        return vector(action(v), n, "invalid Hessian action")
    def feasible(s):
        return [clip(a+clip(b,l-a,u-a),l,u)-a for a,b,l,u in zip(x,s,lo,hi)]
    def prediction(s):
        return -dot(g,s)-.5*dot(s,apply(s)) if norm(s) else 0.
    s = [0.]*n
    r = [-v for v in gfree]
    d = r[:]
    r0 = norm(r)
    rr = dot(r,r)
    reason = "cg_limit"
    iterations = 0
    if not rr:
        reason = "zero_free_gradient"
    for _ in range(max_cg):
        if not rr:
            break
        iterations += 1
        hd = [v if f else 0. for v,f in zip(apply(d),free)]
        curvature = dot(d,hd)
        edge = sphere_edge(s,d,radius)
        if curvature <= 0. or rr >= curvature*edge:
            s = [a+edge*b for a,b in zip(s,d)]
            reason = "negative_curvature" if curvature <= 0. else "trust_boundary"
            break
        alpha = rr/curvature
        s = [a+alpha*b for a,b in zip(s,d)]
        r = [a-alpha*b for a,b in zip(r,hd)]
        if norm(r) <= cg_rtol*r0:
            reason = "cg_converged"
            break
        new = dot(r,r)
        if not new:
            reason = "cg_converged"
            break
        d = [a+(new/rr)*b for a,b in zip(r,d)]
        rr = new
    s = feasible(s)
    pred = prediction(s)
    cauchy = False
    if r0:
        c = [-v for v in gfree]
        curv = dot(c,apply(c))
        t = radius/r0
        if curv > 0:
            t = min(t,dot(c,c)/curv)
        c = feasible([t*v for v in c])
        cp = prediction(c)
        if cp > pred:
            s,pred,cauchy = c,cp,True
    if norm(s) > radius*(1.+1e-10):
        raise ArithmeticError("trust radius violated")
    return {"step":s,"prediction":pred,"cg_reason":reason,"cg_iterations":iterations,
            "active":n-sum(free),"cauchy_fallback":cauchy,"actions":calls}


def calibrate_interface(linearize, initial, lower, upper, prior_mean, prior_sd, *,
                        max_evaluations=80, max_actions=2000, max_iterations=80,
                        max_cg=100, gradient_tolerance=1e-7, cg_rtol=.1,
                        radius=1., min_radius=1e-12, max_radius=100.):
    """Bounded MAP least squares using prior-whitened action-only trust steps.

    Callback derivatives must match the residual and accepted schedule at each
    point. Residuals must already be whitened by observation noise. Stationary
    means first-order box KKT in prior coordinates, not a global optimum.
    """
    n = len(initial)
    if (not n or any(type(v) is not int or v < 1 for v in
                     (max_evaluations,max_actions,max_iterations,max_cg)) or
        not math.isfinite(gradient_tolerance) or gradient_tolerance <= 0 or
        not 0 < cg_rtol < 1 or not all(math.isfinite(v) for v in
                                       (radius,min_radius,max_radius)) or
        not 0 < min_radius <= radius <= max_radius):
        raise ValueError("invalid calibration options")
    p, l, u, mean, sd = (vector(v,n,"invalid calibration vector") for v in
                          (initial,lower,upper,prior_mean,prior_sd))
    if not all(a <= b <= c and s > 0 for a,b,c,s in zip(l,p,u,sd)):
        raise ValueError("invalid bounds or prior scale")
    z, lo, hi = (vector([(a-m)/s for a,m,s in zip(v,mean,sd)],n,"nonfinite prior coordinates")
                 for v in (p,l,u))
    if not all(math.isfinite(b-a) for a,b in zip(lo,hi)):
        raise ValueError("nonfinite prior-coordinate width")
    # An unrepresentable interval must not silently become a fixed variable.
    if any(a < b and c == d for a,b,c,d in zip(l,u,lo,hi)):
        raise ValueError("bounds collapse in prior coordinates")
    evaluations = actions = accepted = rejected = iterations = 0
    dimension = None
    trace = []
    class ActionLimit(Exception): pass
    def physical(v):
        return [a if t == c else b if t == d else clip(m+s*t,a,b)
                for t,c,d,a,b,m,s in zip(v,lo,hi,l,u,mean,sd)]
    def evaluate(v):
        nonlocal evaluations,dimension
        evaluations += 1
        y, op = linearize(physical(v))
        y = list(y)
        if dimension is None:
            dimension = len(y)
        vector(y,dimension,"invalid residual dimension or value")
        if not dimension or getattr(op,"d",None) != n or getattr(op,"m",None) != dimension:
            raise ValueError("operator/residual dimensions")
        gp = vector(op.transpose(y)[0],n,"invalid transpose gradient")
        g = vector([s*a+b for s,a,b in zip(sd,gp,v)],n,"invalid prior gradient")
        cost = .5*(dot(y,y)+dot(v,v))
        if not math.isfinite(cost):
            raise ArithmeticError("nonfinite objective")
        return cost,g,op
    cost,g,op = evaluate(z)
    while True:
        pg = projected_gradient(z,g,lo,hi)
        if pg <= gradient_tolerance:
            reason = "stationary"; break
        if evaluations >= max_evaluations:
            reason = "evaluation_limit"; break
        if actions >= max_actions:
            reason = "action_limit"; break
        if iterations >= max_iterations:
            reason = "iteration_limit"; break
        iterations += 1
        def h(v):
            nonlocal actions
            if actions >= max_actions:
                raise ActionLimit()
            actions += 1
            d = vector([s*a for s,a in zip(sd,v)],n,"invalid physical direction")
            hp = vector(op.gauss_newton(d)[0],n,"invalid normal action")
            return vector([s*a+b for s,a,b in zip(sd,hp,v)],n,"invalid whitened Hessian action")
        try:
            sub = bounded_step(z,g,h,lo,hi,radius,max_cg=max_cg,cg_rtol=cg_rtol)
        except ActionLimit:
            reason = "action_limit"; break
        pred, step = sub["prediction"], sub["step"]
        trial = [clip(a+b,l0,u0) for a,b,l0,u0 in zip(z,step,lo,hi)]
        old_radius = radius
        ratio = None
        take = False
        if pred > 0 and trial != z and physical(trial) != physical(z):
            tc,tg,top = evaluate(trial)
            actual = cost-tc
            ratio = actual/pred
            if not math.isfinite(ratio):
                raise ArithmeticError("nonfinite trust ratio")
            if ratio >= .1 and actual > 0:
                z,cost,g,op = trial,tc,tg,top
                accepted += 1
                take = True
        if not take:
            rejected += 1
        if ratio is None or ratio < .25:
            radius = max(min_radius,.25*radius)
        elif ratio > .75 and norm(step) >= .8*radius:
            radius = min(max_radius,2.*radius)
        trace.append({"iteration":iterations,"accepted":take,"objective":cost,
                      "ratio":ratio,"radius":radius,"prediction":pred,
                      "cg_reason":sub["cg_reason"],"active":sub["active"],
                      "cauchy_fallback":sub["cauchy_fallback"],"actions":actions})
        if not take and old_radius == radius == min_radius:
            reason = "radius_limit"; break
    return {"parameters":physical(z),"objective":cost,"projected_gradient":pg,
            "reason":reason,"evaluations":evaluations,"actions":actions,
            "iterations":iterations,"accepted":accepted,"rejected":rejected,
            "radius":radius,"trace":trace,
            "coordinates":"prior_whitened","scope":"local box-constrained MAP; fixed-schedule derivatives supplied by caller"}
