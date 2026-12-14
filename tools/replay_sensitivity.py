"""Build reduced physical-coordinate sensitivities by fixed-pressure replay.

The caller provides a bounded replay evaluator and a coupled observation
trajectory. Every replay returns observation values followed by the signed
junction residuals. No trial may mutate a committed native model. The pressure
and parameter perturbations are explicit in the caller's physical coordinates.
"""
import math
from interface_adjoint import reduced_derivatives


def require(ok, message):
    if not ok:
        raise ValueError(message)


def columns_from_replay(point, pressures, observations, sigma, lower, upper,
                        evaluate, *, parameter_step, pressure_step,
                        residual_scale, block_width, weights):
    p=list(point);q=list(pressures);y0=list(observations)
    n=len(p);k=len(q);m=len(y0)
    require(0<n<=32 and 0<k<=256 and m>0 and len(sigma)==m and
            len(weights)==m and len(lower)==len(upper)==n,"replay layout")
    require(all(math.isfinite(x) for x in p+q+y0+list(weights)) and
            all(math.isfinite(s) and s>0 for s in sigma),"nonfinite replay input")
    require(math.isfinite(parameter_step) and 0<parameter_step<.25 and
            math.isfinite(pressure_step) and pressure_step>0 and
            math.isfinite(residual_scale) and residual_scale>0,"invalid perturbation scale")
    require(all(math.isfinite(a) and math.isfinite(b) and a<b and a<=v<=b
                for a,b,v in zip(lower,upper,p)),"invalid replay bounds")
    calls=0
    def sample(x,z,purpose):
        nonlocal calls
        calls+=1
        a=list(evaluate(x,z,purpose))
        require(len(a)==m+k and all(math.isfinite(v) for v in a),"replay response")
        return a
    base=sample(p,q,"base")
    replay_error=max(abs(a-b)/s for a,b,s in zip(base[:m],y0,sigma))
    balance=max(abs(v) for v in base[m:])
    require(replay_error<1e-6 and balance<1e-10,"accepted pressure history replay differs")
    def partial(a,b,h):
        require(math.isfinite(h) and h>0,"unrepresentable perturbation")
        col=[(v-w)/h for v,w in zip(a,b)]
        return [x/s for x,s in zip(col[:m],sigma)],[x/residual_scale for x in col[m:]]
    rq=[];yq=[];rp=[];yp=[]
    for j in range(k):
        a=q[:];b=q[:];a[j]+=pressure_step;b[j]-=pressure_step
        y,r=partial(sample(p,a,"pressure_plus_"+str(j)),
                    sample(p,b,"pressure_minus_"+str(j)),a[j]-b[j])
        rq.append(r);yq.append(y)
    for j in range(n):
        h=parameter_step*(upper[j]-lower[j])
        a=p[:];b=p[:];a[j]=min(upper[j],p[j]+h);b[j]=max(lower[j],p[j]-h)
        # Reuse the already verified base at an active bound.
        plus=base if a==p else sample(a,q,"parameter_plus_"+str(j))
        minus=base if b==p else sample(b,q,"parameter_minus_"+str(j))
        y,r=partial(plus,minus,a[j]-b[j]);rp.append(r);yp.append(y)
    tr=lambda a:[list(row) for row in zip(*a)]
    blocks={"R_q":tr(rq),"R_p":tr(rp),"Y_q":tr(yq),"Y_p":tr(yp)}
    out=reduced_derivatives(blocks["R_q"],blocks["R_p"],blocks["Y_q"],blocks["Y_p"],weights,width=block_width)
    return {**out,"partial_blocks":blocks,"replay_observation_error":replay_error,
            "replay_max_junction_m3":balance,"replay_calls":calls}
