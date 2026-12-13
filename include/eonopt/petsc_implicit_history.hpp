#pragma once
#ifdef EONOPT_HAS_PETSC
#include <petscksp.h>
#include <cmath>
#include <utility>
namespace eonopt {
// One accepted implicit stage and explicit history transition:
// R(q,H,p)=0, H_next=G(q,H,p). State/history/parameter spaces may have
// different layouts. All operators borrowed; the caller owns a configured
// KSP for A=R_q and a fixed accepted trajectory.
struct PetscImplicitTransition {
    KSP solver;
    Mat residual_history,residual_parameters;
    Mat endpoint_stage,endpoint_history,endpoint_parameters;
};
struct PetscTransitionSolveAudit {
    PetscInt forward_solves=0,transpose_solves=0,iterations=0,max_iterations=0;
    PetscReal max_relative_residual=0,max_tolerance_ratio=0;
};
namespace implicit_detail {
struct VecWork {
    Vec v=nullptr;VecWork()=default;VecWork(const VecWork&)=delete;VecWork& operator=(const VecWork&)=delete;
    ~VecWork(){if(v)VecDestroy(&v);}
};
inline PetscErrorCode check_solve(KSP solver){
    PetscFunctionBeginUser;KSPConvergedReason reason;PetscCall(KSPGetConvergedReason(solver,&reason));
    PetscCheck(reason>0,PetscObjectComm((PetscObject)solver),PETSC_ERR_NOT_CONVERGED,"Implicit-stage derivative solve failed");PetscFunctionReturn(0);
}
inline PetscErrorCode solve(KSP k,Vec rhs,Vec result,bool transpose,PetscTransitionSolveAudit* audit){
    PetscFunctionBeginUser;
    if(transpose)PetscCall(KSPSolveTranspose(k,rhs,result));else PetscCall(KSPSolve(k,rhs,result));
    PetscCall(check_solve(k));
    if(audit){
        VecWork residual;PetscCall(VecDuplicate(rhs,&residual.v));Mat A=nullptr;PetscCall(KSPGetOperators(k,&A,nullptr));
        if(transpose)PetscCall(MatMultTranspose(A,result,residual.v));else PetscCall(MatMult(A,result,residual.v));
        PetscCall(VecAXPY(residual.v,-1,rhs));PetscReal r=0,b=0,rtol=0,atol=0;
        PetscCall(VecNorm(residual.v,NORM_2,&r));PetscCall(VecNorm(rhs,NORM_2,&b));PetscCall(KSPGetTolerances(k,&rtol,&atol,nullptr,nullptr));
        const PetscReal limit=PetscMax(atol,rtol*b),floor=1e-30;
        PetscCheck(!PetscIsInfOrNanReal(r)&&!PetscIsInfOrNanReal(b)&&r<=5*PetscMax(limit,floor),PetscObjectComm((PetscObject)k),PETSC_ERR_NOT_CONVERGED,
            "Exact %s residual %g exceeds audit limit %g",transpose?"transpose":"forward",(double)r,(double)limit);
        PetscInt its;PetscCall(KSPGetIterationNumber(k,&its));audit->iterations+=its;audit->max_iterations=PetscMax(audit->max_iterations,its);
        audit->max_relative_residual=PetscMax(audit->max_relative_residual,r/PetscMax(b,floor));
        audit->max_tolerance_ratio=PetscMax(audit->max_tolerance_ratio,r/PetscMax(limit,floor));
        if(transpose)++audit->transpose_solves;else ++audit->forward_solves;
    }
    PetscFunctionReturn(0);
}
inline PetscErrorCode check_finite(Vec v){
    PetscFunctionBeginUser;PetscReal n;PetscCall(VecNorm(v,NORM_INFINITY,&n));
    PetscCheck(!PetscIsInfOrNanReal(n),PetscObjectComm((PetscObject)v),PETSC_ERR_FP,"Nonfinite transition derivative");PetscFunctionReturn(0);
}
inline PetscErrorCode check(const PetscImplicitTransition& s){
    PetscFunctionBeginUser;PetscCheck(s.solver&&s.residual_history&&s.residual_parameters&&s.endpoint_stage&&s.endpoint_history&&s.endpoint_parameters,
        PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Incomplete implicit transition");PetscFunctionReturn(0);
}
}
inline PetscErrorCode implicit_transition_tangent(const PetscImplicitTransition& s,Vec old_direction,Vec parameter_direction,
        Vec stage_direction,Vec new_direction,PetscTransitionSolveAudit* audit=nullptr){
    using namespace implicit_detail;
    PetscFunctionBeginUser;PetscCall(check(s));
    MPI_Comm comm=PetscObjectComm((PetscObject)s.solver);
    PetscCheck(old_direction&&parameter_direction&&stage_direction&&new_direction&&new_direction!=old_direction&&
        stage_direction!=old_direction&&stage_direction!=parameter_direction&&new_direction!=parameter_direction&&new_direction!=stage_direction,
        comm,PETSC_ERR_ARG_WRONG,"Tangent vectors missing or aliased");
    VecWork rhs,work,history;
    PetscCall(MatCreateVecs(s.residual_history,nullptr,&rhs.v));PetscCall(VecDuplicate(rhs.v,&work.v));PetscCall(VecDuplicate(new_direction,&history.v));
    PetscCall(MatMult(s.residual_history,old_direction,rhs.v));PetscCall(MatMult(s.residual_parameters,parameter_direction,work.v));
    PetscCall(VecAXPY(rhs.v,1,work.v));PetscCall(VecScale(rhs.v,-1));PetscCall(solve(s.solver,rhs.v,stage_direction,false,audit));
    PetscCall(MatMult(s.endpoint_stage,stage_direction,new_direction));
    PetscCall(MatMult(s.endpoint_history,old_direction,history.v));PetscCall(VecAXPY(new_direction,1,history.v));
    PetscCall(MatMult(s.endpoint_parameters,parameter_direction,history.v));PetscCall(VecAXPY(new_direction,1,history.v));
    PetscCall(check_finite(stage_direction));PetscCall(check_finite(new_direction));PetscFunctionReturn(0);
}
// One reverse step. The caller supplies partial objective derivatives with
// respect to q, H_next and p. 'carry' is future dJ/dH_next. 'gradient' is
// accumulated in place; old_carry is the new dJ/dH. None may alias inputs.
inline PetscErrorCode implicit_transition_reverse(const PetscImplicitTransition& s,Vec stage_cost,Vec endpoint_cost,
        Vec parameter_cost,Vec carry,Vec old_carry,Vec gradient,PetscTransitionSolveAudit* audit=nullptr){
    using namespace implicit_detail;
    PetscFunctionBeginUser;PetscCall(check(s));MPI_Comm comm=PetscObjectComm((PetscObject)s.solver);
    PetscCheck(stage_cost&&endpoint_cost&&parameter_cost&&carry&&old_carry&&gradient&&old_carry!=carry&&old_carry!=stage_cost&&
        old_carry!=endpoint_cost&&old_carry!=parameter_cost&&old_carry!=gradient&&gradient!=parameter_cost&&gradient!=stage_cost&&
        gradient!=endpoint_cost&&gradient!=carry,comm,PETSC_ERR_ARG_WRONG,"Reverse vectors missing or aliased");
    VecWork w,rhs,lambda,old_work,param;
    PetscCall(VecDuplicate(carry,&w.v));PetscCall(MatCreateVecs(s.endpoint_stage,&rhs.v,nullptr));
    PetscCall(MatCreateVecs(s.residual_history,nullptr,&lambda.v));PetscCall(VecDuplicate(old_carry,&old_work.v));PetscCall(VecDuplicate(gradient,&param.v));
    PetscCall(VecWAXPY(w.v,1,endpoint_cost,carry));PetscCall(MatMultTranspose(s.endpoint_stage,w.v,rhs.v));
    PetscCall(VecAXPY(rhs.v,1,stage_cost));PetscCall(solve(s.solver,rhs.v,lambda.v,true,audit));
    PetscCall(MatMultTranspose(s.endpoint_history,w.v,old_carry));
    PetscCall(MatMultTranspose(s.residual_history,lambda.v,old_work.v));PetscCall(VecAXPY(old_carry,-1,old_work.v));
    PetscCall(VecAXPY(gradient,1,parameter_cost));PetscCall(MatMultTranspose(s.endpoint_parameters,w.v,param.v));PetscCall(VecAXPY(gradient,1,param.v));
    PetscCall(MatMultTranspose(s.residual_parameters,lambda.v,param.v));PetscCall(VecAXPY(gradient,-1,param.v));
    PetscCall(check_finite(old_carry));PetscCall(check_finite(gradient));PetscFunctionReturn(0);
}
}
#endif
