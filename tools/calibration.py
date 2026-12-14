"""Small, bounded, normalized-coordinate least-squares calibration.

The forward model returns a finite residual vector, not a scalar cost.
Damped Gauss-Newton uses explicit evaluation budgets and numerical derivatives.
No third-party Python dependency. Suitable for small expensive black-box models.
"""
import math


def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b))


def solve(a,b):
    """Partial-pivot elimination of a small dense system."""
    n=len(b)
    m=[list(row)+[rhs] for row,rhs in zip(a,b)]
    scale=max(abs(x) for row in a for x in row)
    for k in range(n):
        pivot=max(range(k,n),key=lambda i:abs(m[i][k]))
        if abs(m[pivot][k])<=1e-14*scale:
            raise ArithmeticError("singular normal system")
        m[k],m[pivot]=m[pivot],m[k]
        for i in range(k+1,n):
            q=m[i][k]/m[k][k]
            for j in range(k+1,n+1):m[i][j]-=q*m[k][j]
            m[i][k]=0.
    x=[0.]*n
    for i in range(n-1,-1,-1):
        x[i]=(m[i][n]-math.fsum(m[i][j]*x[j] for j in range(i+1,n)))/m[i][i]
    if not all(math.isfinite(v) for v in x):raise ArithmeticError("nonfinite linear solution")
    return x


def calibrate(residual, initial, lower, upper, *, budget=150, step=1e-4, tolerance=1e-7, max_iterations=30, min_unit_step=None,
              jacobian=None, jacobian_budget=None):
    n=len(initial)
    if not n or len(lower)!=n or len(upper)!=n or type(budget) is not int or budget<1 or type(max_iterations) is not int or max_iterations<1 or not (0<step<.25 and 0<tolerance<1):
        raise ValueError("invalid calibration setup")
    if min_unit_step is None:min_unit_step=tolerance*.1
    if type(min_unit_step) not in (int,float) or not math.isfinite(min_unit_step) or not 0<=min_unit_step<1:
        raise ValueError("invalid minimum normalized step")
    if any(not all(math.isfinite(v) for v in (x,l,u)) or not l<u or not l<=x<=u or not math.isfinite(u-l) for x,l,u in zip(initial,lower,upper)):
        raise ValueError("invalid physical bounds")
    # Optional physical-coordinate column provider for an independently
    # differentiated residual. It has a separate explicit call budget.
    # Providers must account for their own forward/replay solves.
    if jacobian is None:
        if jacobian_budget is not None:raise ValueError("jacobian_budget without provider")
    elif not callable(jacobian) or type(jacobian_budget) is not int or jacobian_budget<1:
        raise ValueError("explicit positive jacobian provider budget required")
    widths=[u-l for l,u in zip(lower,upper)]
    x=[(v-l)/(u-l) for v,l,u in zip(initial,lower,upper)]
    derivative_calls=0
    calls=0
    dimension=None
    trace=[]
    class Limit(Exception):pass
    def physical(v):return [l+t*(u-l) for t,l,u in zip(v,lower,upper)]
    def evaluate(v):
        nonlocal calls,dimension
        if calls>=budget:raise Limit()
        calls+=1
        y=list(residual(physical(v)))
        if dimension is None:dimension=len(y)
        if not y or len(y)!=dimension or not all(math.isfinite(z) for z in y):
            raise ValueError("invalid residual")
        value=.5*dot(y,y)
        if not math.isfinite(value):raise ValueError("nonfinite objective")
        return y,value
    y,cost=evaluate(x)
    damping=1e-4
    reason="iteration_limit"
    for iteration in range(max_iterations):
        try:
            cols=[]
            if jacobian is None:
                for j in range(n):
                    a,b=x[:],x[:]
                    a[j]=max(0.,x[j]-step);b[j]=min(1.,x[j]+step)
                    ya=y if a==x else evaluate(a)[0]
                    yb=y if b==x else evaluate(b)[0]
                    cols.append([(v-u)/(b[j]-a[j]) for u,v in zip(ya,yb)])
            else:
                if derivative_calls>=jacobian_budget:
                    reason="jacobian_limit";break
                derivative_calls+=1
                raw=list(jacobian(physical(x),list(y)))
                if len(raw)!=n:raise ValueError("jacobian provider column count")
                for col,width in zip(raw,widths):
                    col=list(col)
                    if len(col)!=dimension or any(type(z) not in (int,float) or not math.isfinite(z) for z in col):
                        raise ValueError("jacobian provider residual dimension or nonfinite value")
                    scaled=[z*width for z in col]
                    if not all(math.isfinite(z) for z in scaled):raise ValueError("scaled Jacobian overflow")
                    cols.append(scaled)
            g=[dot(c,y) for c in cols]
            projected=[v if not ((z<=0 and v>0) or (z>=1 and v<0)) else 0. for z,v in zip(x,g)]
            if max(abs(v) for v in projected)<=tolerance:
                reason="converged";break
            H=[[dot(a,b) for b in cols] for a in cols]
            scale=max(1.,max(H[j][j] for j in range(n)))
            accepted=False
            for _ in range(10):
                A=[row[:] for row in H]
                for j in range(n):A[j][j]+=damping*scale
                try:d=solve(A,[-v for v in g])
                except ArithmeticError:
                    damping*=10;continue
                candidate=[max(0.,min(1.,v+w)) for v,w in zip(x,d)]
                delta=[a-b for a,b in zip(candidate,x)]
                # A gradient tolerance and a step tolerance are different
                # quantities. Zero cutoff permits any representable step;
                # keep the historical cutoff for legacy callers by default.
                if max(abs(v) for v in delta)<=min_unit_step or physical(candidate)==physical(x):
                    damping*=10;continue
                trial,value=evaluate(candidate)
                predicted=-dot(g,delta)-.5*math.fsum(delta[i]*dot(H[i],delta) for i in range(n))
                if value<cost and predicted>0:
                    ratio=(cost-value)/predicted
                    x,y,cost=candidate,trial,value
                    damping=max(1e-12,damping*(.3 if ratio>.75 else 1.))
                    trace.append({"iteration":iteration+1,"objective":cost,"parameters":physical(x),"ratio":ratio})
                    accepted=True
                    break
                damping*=10
            if not accepted:
                reason="stalled";break
        except Limit:
            reason="evaluation_limit";break
    result={"parameters":physical(x),"objective":cost,"residual":y,"evaluations":calls,"reason":reason,"trace":trace}
    if jacobian is not None:
        result["jacobian_evaluations"]=derivative_calls
    return result


def information_2d(columns):
    """Two-column weighted Jacobian: stable eigenvalues of J^T J.
    Reports local practical identifiability in the given parameter coordinates.
    """
    if len(columns)!=2 or len(columns[0])!=len(columns[1]) or not columns[0] or any(not math.isfinite(v) for c in columns for v in c):
        raise ValueError("expected two finite Jacobian columns")
    a,b,c=dot(columns[0],columns[0]),dot(columns[0],columns[1]),dot(columns[1],columns[1])
    largest=.5*(a+c+math.hypot(a-c,2*b))
    # Gram determinant as sum of squared 2x2 minors avoids cancellation.
    det=math.fsum((columns[0][i]*columns[1][j]-columns[0][j]*columns[1][i])**2 for i in range(len(columns[0])) for j in range(i))
    smallest=det/largest if largest>0 else 0.
    return {"eigenvalues":[largest,smallest],"rank":int(largest>0)+int(smallest>1e-9*largest),
            "condition":largest/smallest if smallest>0 else None}


def calibrate_pattern(residual, initial, lower, upper, *, budget=150, step=.01,
                      tolerance=1e-7, max_iterations=30, min_unit_step=None):
    """Bounded coordinate pattern search; same residual contract as calibrate.

    Termination by normalized mesh size is not a stationarity certificate.
    """
    n=len(initial)
    if not n or len(lower)!=n or len(upper)!=n or type(budget) is not int or budget<1 or type(max_iterations) is not int or max_iterations<1 or not 0<tolerance<1:
        raise ValueError("invalid pattern setup")
    if any(not all(math.isfinite(v) for v in (x,l,u)) or not l<u or not l<=x<=u or not math.isfinite(u-l) for x,l,u in zip(initial,lower,upper)):
        raise ValueError("invalid physical bounds")
    widths=[u-l for l,u in zip(lower,upper)]
    x=[(v-l)/w for v,l,w in zip(initial,lower,widths)]
    def physical(q):return [min(u,max(l,l+t*w)) for l,u,t,w in zip(lower,upper,q,widths)]
    calls=0;dimension=None
    def evaluate(q):
        nonlocal calls,dimension
        calls+=1;y=list(residual(physical(q)))
        if dimension is None:dimension=len(y)
        if not y or len(y)!=dimension or not all(math.isfinite(v) for v in y):raise ValueError("invalid residual")
        cost=.5*dot(y,y)
        if not math.isfinite(cost):raise ValueError("nonfinite objective")
        return y,cost
    y,cost=evaluate(x);mesh=.25;trace=[];reason="iteration_limit"
    for i in range(max_iterations):
        if mesh<=tolerance:reason="step_tolerance";break
        best,besty,bestcost=x,y,cost
        exhausted=False
        for j in range(n):
            for sign in (-1.,1.):
                q=x[:];q[j]=min(1.,max(0.,q[j]+sign*mesh))
                if physical(q)==physical(x):continue
                if calls>=budget:exhausted=True;break
                yy,cc=evaluate(q)
                if cc<bestcost:best,besty,bestcost=q,yy,cc
            if exhausted:break
        if bestcost<cost:
            x,y,cost=best,besty,bestcost
            trace.append({"iteration":i+1,"objective":cost,"parameters":physical(x),"mesh":mesh})
        else:mesh*=.5
        if exhausted:reason="evaluation_limit";break
    return {"parameters":physical(x),"objective":cost,"residual":y,"evaluations":calls,
            "reason":reason,"trace":trace,"final_mesh":mesh}


def small_column_svd(columns, relative=1e-8):
    """Scaled one-sided Jacobi SVD for <=8 real columns, without normal equations."""
    n=len(columns)
    if not 1<=n<=8 or not columns[0] or any(len(c)!=len(columns[0]) or not all(math.isfinite(x) for x in c) for c in columns):
        raise ValueError("invalid small Jacobian")
    norms=[math.hypot(*c) for c in columns];scale=max(norms)
    if not math.isfinite(scale):raise ValueError("Jacobian norm overflow")
    v=[[float(i==j) for i in range(n)] for j in range(n)]
    if scale==0:return [0.]*n,v,0
    a=[[x/scale for x in c] for c in columns]
    for sweep in range(80):
        rotated=False
        for i in range(n):
            for j in range(i+1,n):
                x,y=a[i],a[j];alpha=dot(x,x);beta=dot(y,y);gamma=dot(x,y)
                if alpha==0 or beta==0 or abs(gamma)<=1e-14*math.sqrt(alpha)*math.sqrt(beta):continue
                tau=(beta-alpha)/(2*gamma)
                t=math.copysign(1.,tau)/(abs(tau)+math.hypot(1.,tau))
                c=1/math.hypot(1.,t);s=t*c
                a[i]=[c*u-s*w for u,w in zip(x,y)];a[j]=[s*u+c*w for u,w in zip(x,y)]
                x,y=v[i],v[j]
                v[i]=[c*u-s*w for u,w in zip(x,y)];v[j]=[s*u+c*w for u,w in zip(x,y)]
                rotated=True
        if not rotated:break
    sigma=[math.hypot(*c) for c in a]
    order=sorted(range(n),key=lambda j:sigma[j],reverse=True)
    largest=sigma[order[0]]
    rank=sum(sigma[j]>relative*largest for j in order)
    # Only significant columns must satisfy the orthogonality audit.
    for i in order[:rank]:
        for j in order[:rank]:
            if i!=j and abs(dot(a[i],a[j]))>1e-10*sigma[i]*sigma[j]:
                raise ArithmeticError("Jacobi SVD orthogonality audit")
    singular=[sigma[j]*scale for j in order]
    if not all(math.isfinite(x) for x in singular):raise ArithmeticError("singular value overflow")
    return singular,[v[j] for j in order],rank


def inverse_diagnostics(weighted_unit_columns, widths, prior_sd, relative=1e-8):
    """Data Fisher/SVD in unit coordinates; optional local Gaussian posterior.

    Data columns are already divided by known measurement sigma. Widths map
    normalized to physical coordinates. No residual variance is estimated.
    """
    n=len(widths)
    if not 1<=n<=8 or len(weighted_unit_columns)!=n or len(prior_sd)!=n or not all(math.isfinite(w) and w>0 for w in widths):
        raise ValueError("invalid diagnostics dimensions")
    if any(s is not None and (not math.isfinite(s) or s<=0) for s in prior_sd):raise ValueError("invalid prior standard deviation")
    cols=[list(c) for c in weighted_unit_columns]
    singular,_,rank=small_column_svd(cols,relative)
    fisher=[[dot(a,b) for b in cols] for a in cols]
    if not all(math.isfinite(x) for row in fisher for x in row):raise ArithmeticError("Fisher overflow")
    result={"data_rank":rank,"dimension":n,"relative_threshold":relative,"singular_values":singular,
            "condition_jacobian":singular[0]/singular[-1] if rank==n else None,
            "fisher_unit":fisher,"coordinate_system":"parameter interval normalized; measurement sigma weighted",
            "posterior":None}
    prior=[0. if s is None else w/s for w,s in zip(widths,prior_sd)]
    if not all(math.isfinite(x) for x in prior):raise ArithmeticError("prior precision overflow")
    augmented=[c+[prior[i] if i==j else 0. for j in range(n)] for i,c in enumerate(cols)]
    sv,vec,aug_rank=small_column_svd(augmented,relative)
    result["augmented_rank"]=aug_rank
    if aug_rank!=n:
        result["posterior_status"]="rank_deficient";return result
    precision=[[dot(a,b) for b in augmented] for a in augmented]
    # Form covariance from singular vectors, not the inverse of J^T J.
    inv=[1/s for s in sv]
    covariance=[[math.fsum((v[i]*r)*(v[j]*r) for v,r in zip(vec,inv)) for j in range(n)] for i in range(n)]
    if not all(math.isfinite(x) for row in precision+covariance for x in row):raise ArithmeticError("local covariance overflow")
    error=max(abs(dot(precision[i],[covariance[k][j] for k in range(n)])-float(i==j)) for i in range(n) for j in range(n))
    if error>1e-6 or any(covariance[i][i]<=0 for i in range(n)):
        result["posterior_status"]="inverse_audit_failed";result["inverse_error"]=error;return result
    physical=[[(covariance[i][j]*widths[i])*widths[j] for j in range(n)] for i in range(n)]
    if not all(math.isfinite(x) for row in physical for x in row) or any(physical[i][i]<=0 for i in range(n)):
        result["posterior_status"]="physical_covariance_unrepresentable";return result
    sd=[math.sqrt(physical[i][i]) for i in range(n)]
    correlation=[[max(-1.,min(1.,(physical[i][j]/sd[i])/sd[j])) for j in range(n)] for i in range(n)]
    result["posterior_status"]="available"
    result["posterior"]={"covariance_physical":physical,"standard_deviation":sd,"correlation":correlation,
                         "inverse_error":error,"prior_sd":prior_sd,
                         "scope":"local unconstrained Gaussian approximation with declared priors" if any(s is not None for s in prior_sd) else "local data-only Gaussian covariance; no prior"}
    return result
