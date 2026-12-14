#pragma once
#ifdef EONOPT_HAS_PETSC
#include <petscksp.h>
#include <vector>
#include <limits>

namespace eonopt {
// Fixed distributed state/parameter layouts; all callback operations collective.
// Step provider returns borrowed operators valid until the step finishes:
// A=R_k,u_k (KSP), B_l=R_k,u_(k-l), Rp=R_k,p, and fills Ju,Jp.
// No dense global Jacobian is required. Histories can be supplied by checkpoint
// replay, but the caller must own and validate the accepted trajectory.
using PetscHistoryProvider=PetscErrorCode(*)(PetscInt,KSP*,std::vector<Mat>*,Mat*,Vec,Vec,void*);
namespace petsc_history_detail {
struct V {
    Vec x=nullptr;V()=default;V(const V&)=delete;V& operator=(const V&)=delete;
    V(V&& a)noexcept:x(a.x){a.x=nullptr;}~V(){if(x)VecDestroy(&x);}
};
inline PetscErrorCode make(std::vector<V>& out,Vec layout,PetscInt count){
    PetscFunctionBeginUser;out.resize(static_cast<std::size_t>(count));for(auto& v:out){PetscCall(VecDuplicate(layout,&v.x));PetscCall(VecSet(v.x,0));}PetscFunctionReturn(0);
}
inline PetscErrorCode validate(Vec state,Vec p,Vec ju0,Vec jp0,PetscInt steps,PetscInt depth,PetscHistoryProvider provider){
    PetscFunctionBeginUser;
    PetscCheck(state&&p&&ju0&&jp0&&provider&&steps>0&&depth>0&&depth<=steps&&depth<std::numeric_limits<PetscInt>::max(),PETSC_COMM_SELF,PETSC_ERR_ARG_WRONG,"Invalid history derivative setup");
    PetscFunctionReturn(0);
}
inline PetscErrorCode operators(MPI_Comm comm,PetscInt k,PetscInt depth,KSP a,const std::vector<Mat>& lag,Mat rp){
    PetscFunctionBeginUser;PetscCheck(a&&rp&&lag.size()<=static_cast<std::size_t>(PetscMin(k,depth)),comm,PETSC_ERR_ARG_WRONG,"Invalid history operators");
    for(auto m:lag)PetscCheck(m,comm,PETSC_ERR_ARG_NULL,"Null history lag operator");PetscFunctionReturn(0);
}
inline PetscErrorCode converged(KSP k){
    PetscFunctionBeginUser;KSPConvergedReason reason;PetscCall(KSPGetConvergedReason(k,&reason));PetscCheck(reason>0,PetscObjectComm((PetscObject)k),PETSC_ERR_NOT_CONVERGED,"History linear solve failed");PetscFunctionReturn(0);
}
}
// dJ/dp direction using one tangent solve per step; a ring holds at most
// depth+1 distributed state sensitivities, not all time levels.
inline PetscErrorCode petsc_history_tangent(Vec state,Vec parameter,PetscInt steps,PetscInt depth,
        Mat initial_parameter,Vec ju0,Vec jp0,Vec direction,PetscHistoryProvider provider,void* ctx,PetscReal* slope){
    using namespace petsc_history_detail;
    PetscFunctionBeginUser;PetscCall(validate(state,parameter,ju0,jp0,steps,depth,provider));
    MPI_Comm comm=PetscObjectComm((PetscObject)state);
    PetscCheck(direction&&slope,comm,PETSC_ERR_ARG_NULL,"Missing tangent output or direction");
    const PetscInt slots=depth+1;std::vector<V> ring;PetscCall(make(ring,state,slots));
    V rhs,work,ju,jp;PetscCall(VecDuplicate(state,&rhs.x));PetscCall(VecDuplicate(state,&work.x));PetscCall(VecDuplicate(state,&ju.x));PetscCall(VecDuplicate(parameter,&jp.x));
    if(initial_parameter)PetscCall(MatMult(initial_parameter,direction,ring[0].x));
    PetscScalar a,b;PetscCall(VecDot(ju0,ring[0].x,&a));PetscCall(VecDot(jp0,direction,&b));PetscReal total=PetscRealPart(a+b);
    for(PetscInt k=1;k<=steps;++k){
        KSP A=nullptr;Mat Rp=nullptr;std::vector<Mat> lag;PetscCall(VecSet(ju.x,0));PetscCall(VecSet(jp.x,0));
        PetscCall(provider(k,&A,&lag,&Rp,ju.x,jp.x,ctx));PetscCall(operators(comm,k,depth,A,lag,Rp));PetscCall(MatMult(Rp,direction,rhs.x));
        for(std::size_t l=0;l<lag.size();++l){PetscCall(MatMult(lag[l],ring[(k-static_cast<PetscInt>(l)-1)%slots].x,work.x));PetscCall(VecAXPY(rhs.x,1,work.x));}
        PetscCall(VecScale(rhs.x,-1));auto out=ring[k%slots].x;PetscCall(KSPSolve(A,rhs.x,out));PetscCall(converged(A));
        PetscCall(VecDot(ju.x,out,&a));PetscCall(VecDot(jp.x,direction,&b));total+=PetscRealPart(a+b);
    }
    PetscCheck(!PetscIsInfOrNanReal(total),comm,PETSC_ERR_FP,"Nonfinite tangent objective");*slope=total;PetscFunctionReturn(0);
}
// Reverse accumulated history adjoint. Only depth+1 state RHS vectors are
// retained; parameter gradient stays distributed. Initial parameter map may
// be null (parameter-independent initial state).
inline PetscErrorCode petsc_history_adjoint(Vec state,Vec parameter,PetscInt steps,PetscInt depth,
        Mat initial_parameter,Vec ju0,Vec jp0,PetscHistoryProvider provider,void* ctx,Vec gradient){
    using namespace petsc_history_detail;
    PetscFunctionBeginUser;PetscCall(validate(state,parameter,ju0,jp0,steps,depth,provider));
    MPI_Comm comm=PetscObjectComm((PetscObject)state);
    PetscCheck(gradient&&gradient!=jp0&&gradient!=parameter,comm,PETSC_ERR_ARG_WRONG,"Invalid gradient output");
    const PetscInt slots=depth+1;std::vector<V> ring;PetscCall(make(ring,state,slots));
    V ju,jp,lambda,work,param;PetscCall(VecDuplicate(state,&ju.x));PetscCall(VecDuplicate(state,&lambda.x));PetscCall(VecDuplicate(state,&work.x));PetscCall(VecDuplicate(parameter,&jp.x));PetscCall(VecDuplicate(parameter,&param.x));PetscCall(VecCopy(jp0,gradient));
    for(PetscInt k=steps;k>0;--k){
        KSP A=nullptr;Mat Rp=nullptr;std::vector<Mat> lag;PetscCall(VecSet(ju.x,0));PetscCall(VecSet(jp.x,0));
        PetscCall(provider(k,&A,&lag,&Rp,ju.x,jp.x,ctx));PetscCall(operators(comm,k,depth,A,lag,Rp));
        auto carry=ring[k%slots].x;PetscCall(VecAXPY(ju.x,1,carry));PetscCall(VecSet(carry,0));
        PetscCall(KSPSolveTranspose(A,ju.x,lambda.x));PetscCall(converged(A));PetscCall(MatMultTranspose(Rp,lambda.x,param.x));
        PetscCall(VecAXPY(gradient,1,jp.x));PetscCall(VecAXPY(gradient,-1,param.x));
        for(std::size_t l=0;l<lag.size();++l){PetscCall(MatMultTranspose(lag[l],lambda.x,work.x));PetscCall(VecAXPY(ring[(k-static_cast<PetscInt>(l)-1)%slots].x,-1,work.x));}
    }
    if(initial_parameter){PetscCall(VecAXPY(ring[0].x,1,ju0));PetscCall(MatMultTranspose(initial_parameter,ring[0].x,param.x));PetscCall(VecAXPY(gradient,1,param.x));}
    PetscReal norm;PetscCall(VecNorm(gradient,NORM_INFINITY,&norm));PetscCheck(!PetscIsInfOrNanReal(norm),comm,PETSC_ERR_FP,"Nonfinite history gradient");PetscFunctionReturn(0);
}
}
#endif
