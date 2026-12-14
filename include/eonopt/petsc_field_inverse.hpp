#pragma once
#ifdef EONOPT_HAS_PETSC
#include "eonopt/petsc_implicit_history.hpp"
namespace eonopt {
// Specialized distributed coefficient field R(u,p)=(L+diag(p))u-f.
// The caller owns a converged state u, KSP with current A, and symmetric
// PSD observation/prior precision W,Q. Null W denotes identity, null Q
// no prior. Parameter and state layouts match. This is a reaction field
// reference, not the EONSim heterogeneous elasticity derivative.
inline PetscErrorCode reaction_field_value_gradient(KSP k,Vec u,Vec p,Vec observation,Vec mean,
    Mat W,Mat Q,Vec lambda,Vec gradient,PetscReal* value){
    using namespace implicit_detail;
    PetscFunctionBeginUser;
    PetscCheck(k&&u&&p&&observation&&lambda&&gradient&&value&&(!Q||mean)&&lambda!=gradient&&
        lambda!=u&&lambda!=p&&lambda!=observation&&lambda!=mean&&gradient!=u&&gradient!=p&&gradient!=observation&&gradient!=mean,
        PETSC_COMM_SELF,PETSC_ERR_ARG_WRONG,"Invalid coefficient-field value/gradient arguments");
    VecWork residual,weighted,prior;PetscCall(VecDuplicate(u,&residual.v));PetscCall(VecDuplicate(u,&weighted.v));PetscCall(VecDuplicate(p,&prior.v));
    PetscCall(VecWAXPY(residual.v,-1.,observation,u));
    if(W)PetscCall(MatMult(W,residual.v,weighted.v));else PetscCall(VecCopy(residual.v,weighted.v));
    PetscScalar objective;PetscCall(VecDot(residual.v,weighted.v,&objective));*value=.5*PetscRealPart(objective);
    PetscCall(solve(k,weighted.v,lambda,true,nullptr));PetscCall(VecPointwiseMult(gradient,u,lambda));PetscCall(VecScale(gradient,-1.));
    if(Q){
        PetscCall(VecWAXPY(residual.v,-1.,mean,p));PetscCall(MatMult(Q,residual.v,prior.v));PetscScalar v;PetscCall(VecDot(residual.v,prior.v,&v));
        *value+=.5*PetscRealPart(v);PetscCall(VecAXPY(gradient,1.,prior.v));
    }
    PetscCheck(!PetscIsInfOrNanReal(*value),PetscObjectComm((PetscObject)k),PETSC_ERR_FP,"Nonfinite coefficient inverse objective");
    PetscCall(check_finite(gradient));PetscFunctionReturn(0);
}
// Exact reduced Hessian action, including the residual-dependent terms.
// A du = -diag(u) v; A^T d_lambda = W du - diag(v) lambda.
// H v = -diag(lambda) du - diag(u) d_lambda + Q v.
// gauss_newton=true drops both residual-dependent contributions (one
// from d_lambda and one from du). No parameter-size Hessian is assembled.
inline PetscErrorCode reaction_field_hessian_action(KSP k,Vec u,Vec lambda,Vec direction,
    Mat W,Mat Q,Vec output,bool gauss_newton=false){
    using namespace implicit_detail;
    PetscFunctionBeginUser;
    PetscCheck(k&&u&&lambda&&direction&&output&&output!=u&&output!=lambda&&output!=direction,
        PETSC_COMM_SELF,PETSC_ERR_ARG_WRONG,"Invalid coefficient-field Hessian arguments");
    VecWork rhs,du,dl,work;for(auto* v:{&rhs,&du,&dl,&work})PetscCall(VecDuplicate(u,&v->v));
    PetscCall(VecPointwiseMult(rhs.v,u,direction));PetscCall(VecScale(rhs.v,-1.));PetscCall(solve(k,rhs.v,du.v,false,nullptr));
    if(W)PetscCall(MatMult(W,du.v,rhs.v));else PetscCall(VecCopy(du.v,rhs.v));
    if(!gauss_newton){PetscCall(VecPointwiseMult(work.v,direction,lambda));PetscCall(VecAXPY(rhs.v,-1.,work.v));}
    PetscCall(solve(k,rhs.v,dl.v,true,nullptr));PetscCall(VecPointwiseMult(output,u,dl.v));PetscCall(VecScale(output,-1.));
    if(!gauss_newton){PetscCall(VecPointwiseMult(work.v,lambda,du.v));PetscCall(VecAXPY(output,-1.,work.v));}
    if(Q){PetscCall(MatMult(Q,direction,work.v));PetscCall(VecAXPY(output,1.,work.v));}
    PetscCall(check_finite(output));PetscFunctionReturn(0);
}
}
#endif
