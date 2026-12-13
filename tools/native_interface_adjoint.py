#!/usr/bin/env python3
"""Native three-domain fixed-window interface adjoint verification.

Uses the same pinned 0D/1D/3D executable as the accepted inverse. Partial
derivatives of R(q,p), Y(q,p) are centered differences of prescribed-pressure
history replay, not derivatives of the native state kernels. The reduced
implicit tangent/adjoint eliminates the accepted interface pressures exactly
for those partials. A separate fully coupled nonlinear FD is the reference.
"""
import argparse
import copy
import json
import math
from pathlib import Path
from eonopt_run import read_json, write_json, run
from interface_adjoint import reduced_derivatives


def gate(ok, why):
    if not ok:
        raise RuntimeError(why)


def norm(x):
    return math.sqrt(math.fsum(v*v for v in x))


def difference(a,b,h):
    gate(len(a)==len(b) and h>0,"invalid difference")
    return [(v-w)/(2*h) for v,w in zip(a,b)]


def transpose(a):
    return [list(v) for v in zip(*a)]


def relative(a,b):
    return norm([v-w for v,w in zip(a,b)])/max(1e-15,norm(a),norm(b))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path,help="native_multiscale_inverse evidence directory")
    args=parser.parse_args()
    root=args.evidence.resolve(strict=True)
    problem=read_json(root/"problem.json")
    exp=next(e for e in problem["experiments"] if e["role"]=="train")
    spec=read_json(root/exp["spec"])
    p=[v["initial"] for v in problem["parameters"]]
    gate(len(p)==3 and len(exp["observed"])==len(exp["sigma"])==36,"unexpected native fixture")
    sigma=exp["sigma"];target=exp["observed"]
    gate(all(math.isfinite(s) and s>0 for s in sigma),"invalid observation scale")
    receipts=[]
    def evaluate(s,x,folder,purpose):
        rec=run(s,list(x),folder)
        y=rec["responses"]
        gate(len(y)==len(s["responses"]) and all(math.isfinite(v) for v in y),"invalid native response")
        receipts.append({"purpose":purpose,"point":list(x),"key":rec["key"],"cache_hit":rec["cache_hit"]})
        return y
    def coupled(x,purpose):
        return evaluate(spec,x,root/"inverse"/"evaluations",purpose)
    y0=coupled(p,"coupled_base")
    # Exact accepted pressure ordering: [A, interface, V] at each window.
    q=[y0[9*k+j] for k in range(4) for j in range(3)]
    replay=copy.deepcopy(spec)
    replay["parameters"]+=["pressure_"+str(i) for i in range(12)]
    replay["responses"]+=["junction_"+str(i)+"_m3" for i in range(12)]
    replay["identity"]["configuration_id"]+="-prescribed-pressure-history"
    replay["command"]+=["replay"]
    def prescribed(x,z,purpose):
        return evaluate(replay,x+z,root/"interface-replays",purpose)
    base=prescribed(p,q,"prescribed_base")
    replay_error=max(abs(a-b)/s for a,b,s in zip(base[:36],y0,sigma))
    balance=max(abs(v) for v in base[36:])
    gate(replay_error<1e-6 and balance<1e-10,"accepted pressure history replay differs")
    # Scale the volume residual separately from the weighted observation.
    # This is a row scaling only; implicit parameter derivatives are invariant.
    residual_scale=1e-6
    def derivatives(plus,minus,h):
        z=difference(plus,minus,h)
        return [v/s for v,s in zip(z[:36],sigma)],[v/residual_scale for v in z[36:]]
    cq=[];cy=[];cp=[];cz=[];reference=[];direct_gradient=[]
    for j in range(12):
        h=5e-5
        a=q[:];b=q[:];a[j]+=h;b[j]-=h
        y,r=derivatives(prescribed(p,a,"pressure_plus_"+str(j)),
                        prescribed(p,b,"pressure_minus_"+str(j)),h)
        cq.append(r);cy.append(y)
    for j,v in enumerate(problem["parameters"]):
        h=problem["options"]["fd_step"]*(v["upper"]-v["lower"])
        a=p[:];b=p[:];a[j]+=h;b[j]-=h
        gate(v["lower"]<=b[j]<a[j]<=v["upper"],"adjoint check requires interior parameter point")
        y,r=derivatives(prescribed(a,q,"parameter_plus_"+str(j)),
                        prescribed(b,q,"parameter_minus_"+str(j)),h)
        cp.append(r);cz.append(y)
        plus,minus=coupled(a,"coupled_plus_"+str(j)),coupled(b,"coupled_minus_"+str(j))
        reference.append([v/s for v,s in zip(difference(plus,minus,h),sigma)])
        def objective(y):
            return .5*math.fsum(((v-w)/s)**2 for v,w,s in zip(y,target,sigma))
        direct_gradient.append((objective(plus)-objective(minus))/(2*h))
    # Weighted residual is a nonzero observation cotangent at the initial
    # point; use data-only objective, so no prior derivative can mask an error.
    weights=[(a-b)/s for a,b,s in zip(y0,target,sigma)]
    gate(norm(weights)>1e-4,"uninformative adjoint objective")
    out=reduced_derivatives(transpose(cq),transpose(cp),transpose(cy),transpose(cz),weights)
    implicit=transpose(out["jacobian"])
    column_error=[relative(a,b) for a,b in zip(implicit,reference)]
    reference_gradient=[math.fsum(a*b for a,b in zip(c,weights)) for c in reference]
    gradient_error=relative(out["gradient"],reference_gradient)
    objective_error=relative(out["gradient"],direct_gradient)
    report={"schema":1,"parameters":p,"accepted_pressure_history_pa":q,
            "replay_observation_error":replay_error,"replay_max_junction_m3":balance,
            "weighted_observation_jacobian_column_relative_errors":column_error,
            "gradient_relative_error":gradient_error,"objective_fd_relative_error":objective_error,
            "interface_tangent_residual":out["tangent_residual"],"interface_transpose_residual":out["transpose_residual"],
            "tangent_adjoint_dot_error":out["dot_error"],"adjoint_gradient":out["gradient"],
            "reference_gradient":reference_gradient,"direct_objective_fd_gradient":direct_gradient,
            "interface_pressure_tangent_columns":out["pressure_tangent_columns"],
            "weighted_jacobian":out["jacobian"],"reference_weighted_jacobian_columns":reference,
            "partial_blocks":{"R_q":transpose(cq),"R_p":transpose(cp),"Y_q":transpose(cy),"Y_p":transpose(cz)},
            "receipts":receipts,
            "scope":"native fixed-window reduced interface adjoint with numerical partials, not full-field native adjoint"}
    write_json(root/"interface-adjoint-audit.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("receipts","partial_blocks","weighted_jacobian","reference_weighted_jacobian_columns","interface_pressure_tangent_columns")},allow_nan=False))
    gate(max(column_error)<5e-3 and gradient_error<5e-3 and objective_error<5e-3,
         "reduced interface adjoint disagrees with independent fully coupled nonlinear FD")


if __name__=="__main__":
    main()
