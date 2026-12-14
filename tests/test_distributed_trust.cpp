#include "eonopt/petsc_trust_newton.hpp"
#include "eonopt/petsc_ritz_inverse.hpp"
#include <array>
#include <iostream>
using namespace eonopt;
using namespace eonopt::spatial_detail;
namespace {
PetscErrorCode verify(){
    PetscFunctionBeginUser;
    auto comm=PETSC_COMM_WORLD;const PetscInt n=48;
    VecWork x,lo,hi,truth,residual,work,u,v;
    PetscCall(VecCreateMPI(comm,PETSC_DECIDE,n,&x.v));
    for(auto* a:{&lo,&hi,&truth,&residual,&work,&u,&v})PetscCall(VecDuplicate(x.v,&a->v));
    PetscInt begin,end;PetscCall(VecGetOwnershipRange(x.v,&begin,&end));
    for(PetscInt i=begin;i<end;++i){
        PetscCall(VecSetValue(u.v,i,1./std::sqrt(double(n)),INSERT_VALUES));
        PetscCall(VecSetValue(v.v,i,(i%2?1.:-1.)/std::sqrt(double(n)),INSERT_VALUES));
        PetscCall(VecSetValue(truth.v,i,.25+.1*std::sin(.2*i),INSERT_VALUES));
    }
    for(auto a:{u.v,v.v,truth.v}){PetscCall(VecAssemblyBegin(a));PetscCall(VecAssemblyEnd(a));}
    PetscCall(VecSet(x.v,0.));PetscCall(VecSet(lo.v,-1.));PetscCall(VecSet(hi.v,1.));
    PetscTrustAction H=[&](Vec,Vec a,Vec b)->PetscErrorCode{
        PetscCall(VecCopy(a,b));PetscCall(VecScale(b,2.));PetscScalar d,e;
        PetscCall(VecDot(u.v,a,&d));PetscCall(VecDot(v.v,a,&e));
        PetscCall(VecAXPY(b,50*d,u.v));PetscCall(VecAXPY(b,7*e,v.v));return 0;
    };
    PetscInt evals=0,actions=0,pcs=0;
    PetscTrustFG fg=[&](Vec a,PetscReal* f,Vec g)->PetscErrorCode{
        ++evals;PetscCall(VecWAXPY(residual.v,-1.,truth.v,a));PetscCall(H(a,residual.v,g));
        PetscScalar d;PetscCall(VecDot(residual.v,g,&d));*f=.5*d;return 0;
    };
    PetscTrustAction counted=[&](Vec a,Vec b,Vec c)->PetscErrorCode{++actions;return H(a,b,c);};
    PetscShiftedRitzInverse inverse;PetscCall(inverse.initialize(x.v,2.,{u.v,v.v},{50.,7.}));
    PetscCall(MatMult(inverse.get(),truth.v,work.v));PetscCall(H(x.v,work.v,residual.v));
    PetscCall(VecAXPY(residual.v,-1.,truth.v));PetscReal err;PetscCall(VecNorm(residual.v,NORM_INFINITY,&err));
    PetscCheck(err<1e-12,comm,PETSC_ERR_PLIB,"Low-rank inverse differs from exact action");
    PetscTrustAction pc=[&](Vec,Vec a,Vec b)->PetscErrorCode{++pcs;return MatMult(inverse.get(),a,b);};
    PetscTrustOptions o;o.initial_radius=2.;o.max_radius=4.;o.cg_relative_tolerance=1e-12;
    PetscTrustResult result;PetscCall(distributed_trust_newton(x.v,lo.v,hi.v,fg,counted,&result,o,pc));
    PetscCall(VecWAXPY(residual.v,-1.,truth.v,x.v));PetscCall(VecNorm(residual.v,NORM_INFINITY,&err));
    PetscCheck(result.stop==PetscTrustStop::stationary&&err<1e-9&&result.evaluations==evals&&result.actions==actions&&result.pc_actions==pcs&&result.accepted==1,
        comm,PETSC_ERR_PLIB,"Preconditioned distributed Newton mismatch");
    PetscCall(PetscPrintf(comm,"DISTRIBUTED_TRUST controls=%d error=%g objective=%g actions=%d pc_actions=%d PASS\n",
        (int)n,(double)err,(double)result.value,(int)result.actions,(int)result.pc_actions));

    // Disjoint component-wise bounds, including fixed parameters and a
    // negative curvature direction, with independently known KKT solution.
    PetscTrustFG concave=[](Vec a,PetscReal* f,Vec g)->PetscErrorCode{
        PetscCall(VecCopy(a,g));PetscCall(VecScale(g,-1.));PetscScalar d;PetscCall(VecDot(a,g,&d));*f=.5*d;return 0;
    };
    PetscTrustAction neg=[](Vec,Vec a,Vec b)->PetscErrorCode{PetscCall(VecCopy(a,b));PetscCall(VecScale(b,-1.));return 0;};
    PetscCall(VecSet(x.v,.25));PetscCall(VecSet(lo.v,0.));PetscCall(VecSet(hi.v,1.));
    if(begin==0){PetscCall(VecSetValue(lo.v,0,.25,INSERT_VALUES));PetscCall(VecSetValue(hi.v,0,.25,INSERT_VALUES));}
    for(auto a:{lo.v,hi.v}){PetscCall(VecAssemblyBegin(a));PetscCall(VecAssemblyEnd(a));}
    PetscCall(distributed_trust_newton(x.v,lo.v,hi.v,concave,neg,&result,o));
    PetscCall(VecWAXPY(residual.v,-1.,hi.v,x.v));PetscCall(VecNorm(residual.v,NORM_INFINITY,&err));
    PetscCheck(result.stop==PetscTrustStop::stationary&&result.negative_curvature>0&&err<1e-12,
        comm,PETSC_ERR_PLIB,"Distributed bound/negative curvature gate");
    PetscCall(VecSet(x.v,.25));o.max_actions=1;
    PetscCall(distributed_trust_newton(x.v,lo.v,hi.v,concave,neg,&result,o));
    PetscCall(VecShift(x.v,-.25));PetscCall(VecNorm(x.v,NORM_INFINITY,&err));
    PetscCheck(result.stop==PetscTrustStop::action_limit&&result.actions==1&&result.evaluations==1&&err==0.,
        comm,PETSC_ERR_PLIB,"Action budget modified accepted iterate");
    PetscShiftedRitzInverse invalid;PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler,nullptr));
    auto ierr=invalid.initialize(truth.v,2.,{u.v,u.v},{50.,7.});PetscCall(PetscPopErrorHandler());
    PetscCheck(ierr==PETSC_ERR_ARG_WRONG&&!invalid.get(),comm,PETSC_ERR_PLIB,"Nonorthogonal PC accepted");
    PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int rc=1;try{rc=verify()?1:0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
