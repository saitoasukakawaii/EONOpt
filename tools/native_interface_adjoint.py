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
from interface_operator import ReducedInterfaceOperator
from interface_trust import bounded_step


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
    # Reuse existing replay partials and independently coupled FD columns.
    # No additional native solves or dense reduced Jacobian in the action path.
    operator=ReducedInterfaceOperator(transpose(cq),transpose(cp),transpose(cy),transpose(cz))
    direction=[.7,-.3,.5]
    other=[-.2,.8,.4]
    prior=[.1,.2,.3]
    damping=.05
    def dot(a,b):
        return math.fsum(x*y for x,y in zip(a,b))
    jv,_,fwd=operator.tangent(direction)
    jt,_,rev=operator.transpose(weights)
    hv,normal_residual=operator.gauss_newton(direction,prior,damping)
    hu,_=operator.gauss_newton(other,prior,damping)
    ref_jv=[dot(row,direction) for row in transpose(reference)]
    ref_hv=[dot(col,ref_jv)+(a+damping)*v for col,a,v in zip(reference,prior,direction)]
    def identity_error(a,b):
        return abs(a-b)/max(1.,abs(a),abs(b))
    action_audit={
        "tangent_fd_relative_error":relative(jv,ref_jv),
        "transpose_fd_relative_error":relative(jt,reference_gradient),
        "normal_fd_relative_error":relative(hv,ref_hv),
        "transpose_dot_error":identity_error(dot(jv,weights),dot(direction,jt)),
        "normal_symmetry_error":identity_error(dot(other,hv),dot(direction,hu)),
        "normal_energy_error":identity_error(dot(direction,hv),dot(jv,jv)+sum(
            (a+damping)*v*v for a,v in zip(prior,direction))),
        "max_linear_residual":max(fwd,rev,normal_residual),
        "direction":direction,"other_direction":other,"prior_diagonal":prior,
        "damping":damping,"tangent":jv,"transpose":jt,"normal_action":hv,
        "reference_tangent":ref_jv,"reference_normal_action":ref_hv,
    }
    # Audit one frozen-linearization trust step, not an accepted nonlinear
    # step. Reuse the existing native partials and fully coupled FD columns.
    means=[v["prior_mean"] for v in problem["parameters"]]
    scales=[v["prior_sd"] for v in problem["parameters"]]
    z=[(a-b)/s for a,b,s in zip(p,means,scales)]
    lo=[(v["lower"]-m)/s for v,m,s in zip(problem["parameters"],means,scales)]
    hi=[(v["upper"]-m)/s for v,m,s in zip(problem["parameters"],means,scales)]
    gz=[a+s*b for a,s,b in zip(z,scales,jt)]
    def whitened_action(v):
        hp,_=operator.gauss_newton([s*a for s,a in zip(scales,v)])
        return [a+s*b for a,s,b in zip(v,scales,hp)]
    radius=.01
    sub=bounded_step(z,gz,whitened_action,lo,hi,radius,cg_rtol=1e-8)
    step=sub["step"]
    dp=[s*a for s,a in zip(scales,step)]
    dy=[dot(row,dp) for row in transpose(reference)]
    reference_prediction=-dot(weights,dy)-dot(z,step)-.5*(dot(dy,dy)+dot(step,step))
    predicted_error=abs(sub["prediction"]-reference_prediction)/max(
        1e-15,abs(sub["prediction"]),abs(reference_prediction))
    gate(all(a-1e-12<=b+c<=d+1e-12 for a,b,c,d in zip(lo,z,step,hi))
         and norm(step)<=radius*(1.+1e-10),"infeasible reduced trust step")
    gate(sub["prediction"]>0 and reference_prediction>0 and predicted_error<.02,
         "reduced trust prediction disagrees with independent coupled FD")
    trust_audit={"scope":"one frozen-linearization step, no nonlinear trial or acceptance",
                 "prior_mean":means,"prior_sd":scales,"radius":radius,"subproblem":sub,
                 "physical_step":dp,"reference_prediction":reference_prediction,
                 "prediction_relative_error":predicted_error}
    report={"schema":1,"reduced_trust_audit":trust_audit,"reduced_operator_audit":action_audit,"parameters":p,"accepted_pressure_history_pa":q,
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
    gate(max(action_audit[k] for k in ("tangent_fd_relative_error","transpose_fd_relative_error",
                                      "normal_fd_relative_error"))<1e-2,
         "reduced operator differs from independent coupled FD")
    gate(max(action_audit[k] for k in ("transpose_dot_error","normal_symmetry_error",
                                      "normal_energy_error","max_linear_residual"))<1e-8,
         "reduced operator algebra audit failed")


if __name__=="__main__":
    main()
