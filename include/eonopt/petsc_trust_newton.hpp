#pragma once
#ifdef EONOPT_HAS_PETSC
#include "eonopt/petsc_spatial_precision.hpp"
#include <functional>

namespace eonopt {
// All callbacks collective on x's communicator. Objective value must be
// identical on all ranks. H(x) and the optional inverse PC must be fixed
// linear symmetric operators during one outer iteration; PC must be SPD
// on the free subspace. No global parameter vector is collected.
using PetscTrustFG=std::function<PetscErrorCode(Vec,PetscReal*,Vec)>;
using PetscTrustAction=std::function<PetscErrorCode(Vec,Vec,Vec)>;
enum class PetscTrustStop {stationary,evaluation_limit,action_limit,iteration_limit,radius_limit};
struct PetscTrustOptions {
    PetscInt max_iterations=200,max_evaluations=201,max_actions=5000,max_cg_iterations=100;
    PetscReal gradient_tolerance=1e-8,cg_relative_tolerance=.1;
    PetscReal initial_radius=.25,min_radius=1e-12,max_radius=10.,accept_ratio=.1;
};
struct PetscTrustResult {
    PetscReal value=0.,projected_gradient=0.,radius=0.;
    PetscInt iterations=0,evaluations=0,actions=0,pc_actions=0,accepted=0,rejected=0,negative_curvature=0;
    PetscTrustStop stop=PetscTrustStop::iteration_limit;
};
namespace distributed_trust_detail {
inline PetscErrorCode finite(Vec x){
    PetscFunctionBeginUser;PetscReal n;PetscCall(VecNorm(x,NORM_INFINITY,&n));
    PetscCheck(std::isfinite(n),PetscObjectComm((PetscObject)x),PETSC_ERR_FP,"Nonfinite distributed trust vector");
    PetscFunctionReturn(0);
}
inline PetscErrorCode mask(Vec x,Vec g,Vec lo,Vec hi,Vec free){
    PetscFunctionBeginUser;
    const PetscScalar *a,*b,*l,*u;PetscScalar* m;PetscInt n;
    PetscCall(VecGetLocalSize(x,&n));PetscCall(VecGetArrayRead(x,&a));PetscCall(VecGetArrayRead(g,&b));
    PetscCall(VecGetArrayRead(lo,&l));PetscCall(VecGetArrayRead(hi,&u));PetscCall(VecGetArray(free,&m));
    for(PetscInt i=0;i<n;++i)m[i]=(l[i]<u[i]&&!(a[i]<=l[i]&&b[i]>0)&&!(a[i]>=u[i]&&b[i]<0))?1.:0.;
    PetscCall(VecRestoreArray(free,&m));PetscCall(VecRestoreArrayRead(hi,&u));PetscCall(VecRestoreArrayRead(lo,&l));
    PetscCall(VecRestoreArrayRead(g,&b));PetscCall(VecRestoreArrayRead(x,&a));
    PetscFunctionReturn(0);
}
inline PetscErrorCode project(Vec y,Vec lo,Vec hi){
    PetscFunctionBeginUser;PetscCall(VecPointwiseMax(y,y,lo));PetscCall(VecPointwiseMin(y,y,hi));PetscFunctionReturn(0);
}
inline PetscErrorCode edge(Vec s,Vec d,PetscReal radius,PetscReal* t){
    PetscFunctionBeginUser;PetscReal sn,dn;PetscScalar sd;
    PetscCall(VecNorm(s,NORM_2,&sn));PetscCall(VecNorm(d,NORM_2,&dn));PetscCall(VecDot(s,d,&sd));
    PetscCheck(dn>0&&std::isfinite(sn)&&std::isfinite(dn)&&std::isfinite(sd),PetscObjectComm((PetscObject)s),PETSC_ERR_FP,"Invalid trust boundary direction");
    const auto q=(sd/dn)/radius,z=sn/radius,gap=std::max(PetscReal(0),(1-z)*(1+z));
    const auto root=std::hypot(q,std::sqrt(gap));
    *t=(radius/dn)*(q>0?gap/(root+q):root-q);
    PetscCheck(std::isfinite(*t)&&*t>=0,PetscObjectComm((PetscObject)s),PETSC_ERR_FP,"Invalid trust boundary step");
    PetscFunctionReturn(0);
}
}
// Steihaug preconditioned CG with a Euclidean trust sphere, box projection,
// a projected Cauchy comparison, true objective acceptance and box KKT
// residual. x contains only the last accepted iterate, including on limits.
// No PETSc options override the algorithm. First-order stationarity only.
inline PetscErrorCode distributed_trust_newton(Vec x,Vec lo,Vec hi,const PetscTrustFG& fg,
    const PetscTrustAction& hv,PetscTrustResult* out,const PetscTrustOptions& o={},const PetscTrustAction& inverse_pc={}){
    static_assert(std::is_same<PetscScalar,double>::value,"distributed trust Newton requires real double PETSc");
    using namespace spatial_detail;
    using namespace distributed_trust_detail;
    PetscFunctionBeginUser;
    PetscCheck(x&&lo&&hi&&x!=lo&&x!=hi&&fg&&hv&&out,PETSC_COMM_SELF,PETSC_ERR_ARG_WRONG,"Missing distributed Newton arguments");
    MPI_Comm comm=PetscObjectComm((PetscObject)x);
    PetscCall(same_layout(x,lo));PetscCall(same_layout(x,hi));
    PetscCall(finite(x));PetscCall(finite(lo));PetscCall(finite(hi));
    auto pos=[](PetscReal a){return std::isfinite(a)&&a>0;};
    PetscCheck(o.max_iterations>0&&o.max_evaluations>0&&o.max_actions>0&&o.max_cg_iterations>0&&
        pos(o.gradient_tolerance)&&pos(o.cg_relative_tolerance)&&o.cg_relative_tolerance<1&&
        pos(o.min_radius)&&pos(o.initial_radius)&&pos(o.max_radius)&&o.min_radius<=o.initial_radius&&o.initial_radius<=o.max_radius&&
        pos(o.accept_ratio)&&o.accept_ratio<.25,comm,PETSC_ERR_ARG_WRONG,"Invalid distributed Newton options");
    VecWork g,tg,s,r,z,d,hd,free,trial,c,hc;
    for(auto* a:{&g,&tg,&s,&r,&z,&d,&hd,&free,&trial,&c,&hc})PetscCall(VecDuplicate(x,&a->v));
    PetscReal min;
    PetscCall(VecWAXPY(r.v,-1.,lo,x));PetscCall(finite(r.v));PetscCall(VecMin(r.v,nullptr,&min));
    PetscCheck(min>=0,comm,PETSC_ERR_ARG_WRONG,"Initial parameter below lower bound");
    PetscCall(VecWAXPY(r.v,-1.,x,hi));PetscCall(finite(r.v));PetscCall(VecMin(r.v,nullptr,&min));
    PetscCheck(min>=0,comm,PETSC_ERR_ARG_WRONG,"Initial parameter above upper bound");
    PetscCall(VecWAXPY(r.v,-1.,lo,hi));PetscCall(finite(r.v));
    PetscTrustResult result;result.radius=o.initial_radius;
    auto evaluate=[&](Vec p,Vec grad,PetscReal* value)->PetscErrorCode{
        ++result.evaluations;*value=std::numeric_limits<PetscReal>::quiet_NaN();
        PetscCall(VecSet(grad,std::numeric_limits<PetscReal>::quiet_NaN()));
        PetscCall(fg(p,value,grad));PetscCall(finite(grad));
        PetscReal mn,mx;PetscCallMPI(MPI_Allreduce(value,&mn,1,MPIU_REAL,MPI_MIN,comm));PetscCallMPI(MPI_Allreduce(value,&mx,1,MPIU_REAL,MPI_MAX,comm));
        int ok=std::isfinite(*value),all;PetscCallMPI(MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,comm));
        PetscCheck(all&&mn==mx,comm,PETSC_ERR_FP,"Nonfinite or rank-inconsistent objective");
        return 0;
    };
    auto action=[&](Vec a,Vec b)->PetscErrorCode{
        ++result.actions;PetscCall(hv(x,a,b));PetscCall(finite(b));return 0;
    };
    auto pc=[&]()->PetscErrorCode{
        if(inverse_pc){++result.pc_actions;PetscCall(inverse_pc(x,r.v,z.v));PetscCall(finite(z.v));}
        else PetscCall(VecCopy(r.v,z.v));
        PetscCall(VecPointwiseMult(z.v,z.v,free.v));return 0;
    };
    auto finish=[&](PetscTrustStop why){result.stop=why;*out=result;};
    PetscCall(evaluate(x,g.v,&result.value));
    for(;;){
        PetscCall(VecWAXPY(trial.v,-1.,g.v,x));PetscCall(project(trial.v,lo,hi));
        PetscCall(VecAXPY(trial.v,-1.,x));PetscCall(VecNorm(trial.v,NORM_INFINITY,&result.projected_gradient));
        PetscCheck(std::isfinite(result.projected_gradient),comm,PETSC_ERR_FP,"Invalid projected gradient");
        if(result.projected_gradient<=o.gradient_tolerance){finish(PetscTrustStop::stationary);PetscFunctionReturn(0);}
        if(result.evaluations>=o.max_evaluations){finish(PetscTrustStop::evaluation_limit);PetscFunctionReturn(0);}
        if(result.iterations>=o.max_iterations){finish(PetscTrustStop::iteration_limit);PetscFunctionReturn(0);}
        if(result.actions>=o.max_actions){finish(PetscTrustStop::action_limit);PetscFunctionReturn(0);}
        ++result.iterations;PetscCall(mask(x,g.v,lo,hi,free.v));
        PetscCall(VecPointwiseMult(r.v,g.v,free.v));PetscCall(VecScale(r.v,-1.));PetscCall(VecSet(s.v,0.));
        PetscReal r0,rn;PetscScalar rz;PetscCall(VecNorm(r.v,NORM_2,&r0));PetscCall(pc());PetscCall(VecDot(r.v,z.v,&rz));PetscCall(VecCopy(z.v,d.v));
        for(PetscInt k=0;k<o.max_cg_iterations;++k){
            PetscCheck(rz>0&&std::isfinite(rz),comm,PETSC_ERR_ARG_WRONG,"Inverse PC not positive on free residual");
            if(result.actions>=o.max_actions){finish(PetscTrustStop::action_limit);PetscFunctionReturn(0);}
            PetscCall(action(d.v,hd.v));PetscCall(VecPointwiseMult(hd.v,hd.v,free.v));
            PetscScalar curvature;PetscCall(VecDot(d.v,hd.v,&curvature));PetscReal boundary;PetscCall(edge(s.v,d.v,result.radius,&boundary));
            PetscCheck(std::isfinite(curvature),comm,PETSC_ERR_FP,"Nonfinite Newton curvature");
            if(curvature<=0){++result.negative_curvature;PetscCall(VecAXPY(s.v,boundary,d.v));break;}
            const PetscReal a=rz/curvature;
            if(a>=boundary){PetscCall(VecAXPY(s.v,boundary,d.v));break;}
            PetscCall(VecAXPY(s.v,a,d.v));PetscCall(VecAXPY(r.v,-a,hd.v));PetscCall(VecNorm(r.v,NORM_2,&rn));
            if(rn<=o.cg_relative_tolerance*r0)break;
            if(k+1==o.max_cg_iterations)break;
            PetscCall(pc());PetscScalar next;PetscCall(VecDot(r.v,z.v,&next));
            PetscCheck(next>0&&std::isfinite(next),comm,PETSC_ERR_ARG_WRONG,"Nonpositive PC recurrence");
            PetscCall(VecAYPX(d.v,next/rz,z.v));rz=next;
        }
        auto feasible=[&](Vec step)->PetscErrorCode{
            PetscCall(VecWAXPY(trial.v,1.,step,x));PetscCall(project(trial.v,lo,hi));
            PetscCall(VecWAXPY(step,-1.,x,trial.v));return 0;
        };
        auto predicted=[&](Vec step,PetscReal* pred)->PetscErrorCode{
            PetscReal norm;PetscCall(VecNorm(step,NORM_2,&norm));*pred=0.;
            if(norm>0){PetscCall(action(step,hd.v));PetscScalar a,b;PetscCall(VecDot(g.v,step,&a));PetscCall(VecDot(step,hd.v,&b));*pred=-a-.5*b;}
            PetscCheck(std::isfinite(*pred),comm,PETSC_ERR_FP,"Invalid predicted reduction");return 0;
        };
        PetscCall(feasible(s.v));PetscReal pred;
        if(result.actions>=o.max_actions){finish(PetscTrustStop::action_limit);PetscFunctionReturn(0);}
        PetscCall(predicted(s.v,&pred));
        PetscCall(VecPointwiseMult(c.v,g.v,free.v));PetscCall(VecScale(c.v,-1.));PetscReal cn;PetscCall(VecNorm(c.v,NORM_2,&cn));
        if(cn>0){
            if(result.actions>=o.max_actions){finish(PetscTrustStop::action_limit);PetscFunctionReturn(0);}
            PetscCall(action(c.v,hc.v));PetscScalar curv;PetscCall(VecDot(c.v,hc.v,&curv));
            PetscCheck(std::isfinite(curv),comm,PETSC_ERR_FP,"Invalid Cauchy curvature");
            PetscReal t=result.radius/cn;if(curv>0)t=std::min(t,cn*(cn/curv));
            PetscCall(VecScale(c.v,t));PetscCall(feasible(c.v));
            if(result.actions>=o.max_actions){finish(PetscTrustStop::action_limit);PetscFunctionReturn(0);}
            PetscReal cp;PetscCall(predicted(c.v,&cp));if(cp>pred){pred=cp;PetscCall(VecCopy(c.v,s.v));}
        }
        if(!(pred>0)){
            ++result.rejected;const auto next=std::max(o.min_radius,.25*result.radius);
            if(next==result.radius){finish(PetscTrustStop::radius_limit);PetscFunctionReturn(0);}
            result.radius=next;continue;
        }
        PetscCall(VecWAXPY(trial.v,1.,s.v,x));PetscCall(project(trial.v,lo,hi));
        PetscReal f;PetscCall(evaluate(trial.v,tg.v,&f));const auto actual=result.value-f,rho=actual/pred;
        PetscCheck(std::isfinite(actual)&&std::isfinite(rho),comm,PETSC_ERR_FP,"Nonfinite trust ratio");
        const auto old=result.radius;PetscReal sn;PetscCall(VecNorm(s.v,NORM_2,&sn));
        if(rho<.25)result.radius=std::max(o.min_radius,.25*result.radius);
        else if(rho>.75&&sn>=.8*result.radius)result.radius=result.radius>=.5*o.max_radius?o.max_radius:2.*result.radius;
        if(rho>=o.accept_ratio&&actual>0){
            PetscCall(VecCopy(trial.v,x));PetscCall(VecCopy(tg.v,g.v));result.value=f;++result.accepted;
        }else{
            ++result.rejected;
            if(result.radius==old&&old==o.min_radius){finish(PetscTrustStop::radius_limit);PetscFunctionReturn(0);}
        }
    }
}
} // namespace eonopt
#endif
