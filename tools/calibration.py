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
