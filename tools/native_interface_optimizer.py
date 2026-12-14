#!/usr/bin/env python3
"""Fit the actual pinned three-domain ring using the reduced replay Jacobian.

Consumes the already generated train and holdout targets and exact receipts
from native_multiscale_inverse. The optimizer uses the interface-reduced
Jacobian, NOT finite differences of fully coupled model outputs. Independent
fully coupled FD is retained only as the terminal acceptance audit.
"""
import argparse
import copy
import json
import math
from pathlib import Path
from calibration import calibrate,dot
from inverse_problem import load_problem,posterior
from eonopt_run import run,read_json,write_json,request,canonical,digest
from replay_sensitivity import columns_from_replay


def gate(ok,message):
    if not ok:raise RuntimeError(message)


def norm(a):
    return math.sqrt(dot(a,a))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence",type=Path);args=cli.parse_args()
    root=args.evidence.resolve(strict=True)
    p=load_problem(root/"problem.json")
    gate(len(p["names"])==3 and len(p["experiments"])==2,"unexpected native fixture")
    train=next(e for e in p["experiments"] if e["role"]=="train")
    held=next(e for e in p["experiments"] if e["role"]=="holdout")
    gate(len(train["observed"])==len(held["observed"])==36,"unexpected observation shape")
    base_spec=train["spec"];held_spec=held["spec"]
    replay=copy.deepcopy(base_spec)
    replay["parameters"]+=["pressure_"+str(i) for i in range(12)]
    replay["responses"]+=["junction_"+str(i)+"_m3" for i in range(12)]
    replay["identity"]["configuration_id"]+="-prescribed-pressure-history"
    replay["command"]+=["replay"]
    outdir=root/"interface-optimizer";outdir.mkdir(exist_ok=False)
    # Freeze the same solver identity for every replay and coupled evaluation.
    specs={"train":base_spec,"holdout":held_spec,"replay":replay}
    def identity(spec,x):
        req,_=request(spec,x);s=dict(req);s.pop("parameters")
        return req,digest(canonical(s))
    frozen={name:identity(spec,p["initial"]+([0.]*12 if name=="replay" else []))[1]
            for name,spec in specs.items()}
    records=[];linearizations=[];max_requests=450
    def response(name,x,purpose):
        gate(len(records)<max_requests,"native derivative inverse request budget exhausted")
        spec=specs[name];req,key=identity(spec,list(x))
        gate(key==frozen[name],"native solver identity drift")
        folder=root/("interface-replays" if name=="replay" else "inverse/evaluations")
        rec=run(spec,list(x),folder)
        gate(rec["key"]==digest(canonical(req)),"staged request identity drift")
        y=rec["responses"];gate(len(y)==len(spec["responses"]) and all(math.isfinite(v) for v in y),"invalid response")
        records.append({"kind":name,"purpose":purpose,"point":list(x),"key":rec["key"],
                        "cache_hit":bool(rec["cache_hit"])})
        return y
    def weighted(y,e):
        return [(v-o)/s for v,o,s in zip(y,e["observed"],e["sigma"])]
    def prior(x):
        return [(v-m)/s for v,m,s in zip(x,p["mean"],p["sd"])]
    def residual(x):
        return weighted(response("train",x,"objective"),train)+prior(x)
    def jacobian(x,res):
        y=response("train",x,"linearization_base")
        w=weighted(y,train)
        gate(w+prior(x)==res,"Jacobian base differs from optimizer accepted residual")
        q=[y[9*k+j] for k in range(4) for j in range(3)]
        start=len(records)
        def prescribed(a,b,purpose):
            return response("replay",a+b,purpose)
        lin=columns_from_replay(x,q,y,train["sigma"],p["lower"],p["upper"],prescribed,
              parameter_step=p["options"]["fd_step"],pressure_step=5e-5,
              residual_scale=1e-6,block_width=3,weights=w)
        cols=[list(v) for v in zip(*lin["jacobian"])]
        linearizations.append({"point":list(x),"replay_requests":len(records)-start,
                               "replay_error":lin["replay_observation_error"],
                               "tangent_residual":lin["tangent_residual"],
                               "transpose_residual":lin["transpose_residual"],
                               "dot_error":lin["dot_error"],"data_gradient":lin["gradient"],
                               "physical_columns":cols})
        write_json(outdir/"linearizations.json",linearizations)
        return [col+[1/p["sd"][j] if i==j else 0. for i in range(len(x))]
                for j,col in enumerate(cols)]
    opts=p["options"];x0=p["initial"]
    before=weighted(response("train",x0,"initial_audit"),train)
    held_before=weighted(response("holdout",x0,"initial_holdout"),held)
    result=calibrate(residual,x0,p["lower"],p["upper"],budget=opts["budget"],
                     step=opts["fd_step"],tolerance=opts["gradient_tolerance"],
                     max_iterations=opts["iterations"],min_unit_step=0.,
                     jacobian=jacobian,jacobian_budget=opts["iterations"])
    x=result["parameters"]
    final=weighted(response("train",x,"final_audit"),train)
    held_final=weighted(response("holdout",x,"final_holdout"),held)
    # Independent full coupled FD at recovered point. Do not use these
    # columns in the optimizer; they certify its terminal stationarity.
    reference=[]
    for j,(l,u) in enumerate(zip(p["lower"],p["upper"])):
        h=opts["fd_step"]*(u-l);a=x[:];b=x[:]
        a[j]=min(u,x[j]+h);b[j]=max(l,x[j]-h)
        ya=weighted(response("train",a,"terminal_fd_plus"),train)
        yb=weighted(response("train",b,"terminal_fd_minus"),train)
        gate(a[j]>b[j],"invalid terminal FD step")
        reference.append([(v-w)/(a[j]-b[j]) for v,w in zip(ya,yb)])
    reduced_final=linearizations[-1]
    gate(reduced_final["point"]==x,"optimizer did not finish with a current derivative")
    cols=reduced_final["physical_columns"]
    col_error=max(norm([a-b for a,b in zip(c,d)])/max(1e-15,norm(c),norm(d))
                  for c,d in zip(cols,reference))
    g=[(dot(c,final)+(v-m)/s**2)*(u-l) for c,v,m,s,l,u in
       zip(reference,x,p["mean"],p["sd"],p["lower"],p["upper"])]
    projected=max(abs(0. if (v<=l and d>0) or (v>=u and d<0) else d)
                  for v,l,u,d in zip(x,p["lower"],p["upper"],g))
    cov=posterior(cols,p["sd"]);refcov=posterior(reference,p["sd"])
    cov_error=norm([a-b for c,d in zip(cov["covariance"],refcov["covariance"]) for a,b in zip(c,d)])/max(
        1e-15,norm([v for c in refcov["covariance"] for v in c]))
    truth=read_json(root/"acceptance.json")["truth"]
    error=max(abs(v/t-1) for v,t in zip(x,truth))
    report={"schema":1,"calibration":result,"truth":truth,
            "max_relative_parameter_error":error,"initial":.5*dot(before,before),
            "final":.5*dot(final,final),"holdout_initial":.5*dot(held_before,held_before),
            "holdout_final":.5*dot(held_final,held_final),
            "terminal_weighted_jacobian_relative_error":col_error,
            "terminal_independent_projected_gradient":projected,
            "posterior":cov,"posterior_covariance_relative_error":cov_error,
            "request_budget":max_requests,"requests":len(records),
            "actual_solver_calls":sum(not r["cache_hit"] for r in records),
            "replay_requests":sum(r["kind"]=="replay" for r in records),
            "runtime_identity":frozen,"receipts":records,
            "scope":"reduced replay Jacobian drives Gauss-Newton; no native full-field adjoint or speedup claim"}
    write_json(outdir/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("receipts","posterior","runtime_identity")},allow_nan=False))
    gate(result["reason"]=="converged" and result["jacobian_evaluations"]==len(linearizations)
         and projected<=opts["gradient_tolerance"]+1e-12 and error<5e-5
         and col_error<5e-3 and cov_error<5e-3
         and report["final"]<1e-6*report["initial"] and report["holdout_final"]<1e-6*report["holdout_initial"],
         "native interface derivative-driven inverse acceptance failed")


if __name__=="__main__":
    main()
