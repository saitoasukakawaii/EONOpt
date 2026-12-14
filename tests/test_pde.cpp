#include "eonopt/hpc_backends.hpp"
#include <petscksp.h>
#include <cmath>
#include <iostream>

// Distributed 1-D Poisson source-control inverse problem, using actual KSP
// state and adjoint solves within each TAO objective/gradient evaluation.
// The analytic discrete eigenmode optimum is independent of the optimizer.
namespace {
constexpr PetscInt n=24;
constexpr PetscReal alpha=.001, amplitude=.15;
struct Problem {
    Mat A=nullptr; KSP ksp=nullptr;
    Vec target=nullptr,u=nullptr,residual=nullptr;
    ~Problem(){VecDestroy(&residual);VecDestroy(&u);VecDestroy(&target);KSPDestroy(&ksp);MatDestroy(&A);}
};
struct Vectors {
    Vec p=nullptr,lo=nullptr,hi=nullptr,g=nullptr,d=nullptr,trial=nullptr,exact=nullptr;
    ~Vectors(){VecDestroy(&exact);VecDestroy(&trial);VecDestroy(&d);VecDestroy(&g);VecDestroy(&hi);VecDestroy(&lo);VecDestroy(&p);}
};
PetscErrorCode value_gradient(Tao,Vec p,PetscReal* objective,Vec g,void* raw) {
    PetscFunctionBeginUser;
    auto& c=*static_cast<Problem*>(raw);
    PetscCall(KSPSolve(c.ksp,p,c.u));
    PetscCall(VecWAXPY(c.residual,-1.,c.target,c.u));
    PetscScalar pp=0,rr=0;
    PetscCall(VecDot(p,p,&pp));PetscCall(VecDot(c.residual,c.residual,&rr));
    *objective=.5*(PetscRealPart(rr)+alpha*PetscRealPart(pp));
    // A^T lambda = u-target, dJ/dp = lambda + alpha p.
    PetscCall(KSPSolveTranspose(c.ksp,c.residual,g));
    PetscCall(VecAXPY(g,alpha,p));
    PetscFunctionReturn(0);
}
PetscErrorCode verify() {
    PetscFunctionBeginUser;
    Problem c; Vectors v;
    const PetscReal h=1./(n+1),invh2=1./(h*h);
    const PetscReal pi=std::acos(-1.);
    const PetscReal eigen=4*invh2*std::pow(std::sin(pi*h/2),2);
    const PetscReal control_amplitude=eigen*amplitude/(1+alpha*eigen*eigen);
    PetscCall(MatCreateAIJ(PETSC_COMM_WORLD,PETSC_DECIDE,PETSC_DECIDE,n,n,3,nullptr,1,nullptr,&c.A));
    PetscInt begin=0,end=0;
    PetscCall(MatGetOwnershipRange(c.A,&begin,&end));
    for(PetscInt i=begin;i<end;++i){
        PetscCall(MatSetValue(c.A,i,i,2*invh2,INSERT_VALUES));
        if(i>0)PetscCall(MatSetValue(c.A,i,i-1,-invh2,INSERT_VALUES));
        if(i+1<n)PetscCall(MatSetValue(c.A,i,i+1,-invh2,INSERT_VALUES));
    }
    PetscCall(MatAssemblyBegin(c.A,MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(c.A,MAT_FINAL_ASSEMBLY));
    PetscCall(MatSetOption(c.A,MAT_SYMMETRIC,PETSC_TRUE));
    PetscCall(KSPCreate(PETSC_COMM_WORLD,&c.ksp));
    PetscCall(KSPSetOperators(c.ksp,c.A,c.A));
    PetscCall(KSPSetType(c.ksp,KSPCG));
    PC pc=nullptr;PetscCall(KSPGetPC(c.ksp,&pc));PetscCall(PCSetType(pc,PCJACOBI));
    PetscCall(KSPSetTolerances(c.ksp,1e-13,1e-14,PETSC_DEFAULT,200));
    PetscCall(KSPSetErrorIfNotConverged(c.ksp,PETSC_TRUE));
    PetscCall(MatCreateVecs(c.A,&v.p,&c.u));
    PetscCall(VecDuplicate(c.u,&c.target));PetscCall(VecDuplicate(c.u,&c.residual));
    PetscCall(VecDuplicate(v.p,&v.lo));PetscCall(VecDuplicate(v.p,&v.hi));
    PetscCall(VecDuplicate(v.p,&v.g));PetscCall(VecDuplicate(v.p,&v.d));
    PetscCall(VecDuplicate(v.p,&v.trial));PetscCall(VecDuplicate(v.p,&v.exact));
    PetscCall(VecGetOwnershipRange(v.p,&begin,&end));
    for(PetscInt i=begin;i<end;++i){
        PetscReal s=std::sin(pi*h*(i+1));
        PetscCall(VecSetValue(c.target,i,amplitude*s,INSERT_VALUES));
        PetscCall(VecSetValue(v.exact,i,control_amplitude*s,INSERT_VALUES));
        PetscCall(VecSetValue(v.d,i,std::cos(2*pi*h*(i+1)),INSERT_VALUES));
    }
    for(Vec a:{c.target,v.exact,v.d}){PetscCall(VecAssemblyBegin(a));PetscCall(VecAssemblyEnd(a));}
    PetscCall(VecSet(v.p,.4));PetscCall(VecSet(v.lo,0));PetscCall(VecSet(v.hi,2));
    PetscReal f=0,plus=0,minus=0;PetscScalar slope=0;
    PetscCall(value_gradient(nullptr,v.p,&f,v.g,&c));PetscCall(VecDot(v.g,v.d,&slope));
    const PetscReal eps=1e-5;
    PetscCall(VecWAXPY(v.trial,eps,v.d,v.p));PetscCall(value_gradient(nullptr,v.trial,&plus,v.g,&c));
    PetscCall(VecWAXPY(v.trial,-eps,v.d,v.p));PetscCall(value_gradient(nullptr,v.trial,&minus,v.g,&c));
    const PetscReal gradient_error=std::abs((plus-minus)/(2*eps)-PetscRealPart(slope));
    PetscCheck(gradient_error<1e-8,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Poisson adjoint finite-difference mismatch");
    auto result=eonopt::optimize_tao(v.p,v.lo,v.hi,value_gradient,&c,1000,300);
    PetscCheck(result.reason>0,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Poisson TAO did not converge");
    PetscCall(VecWAXPY(v.trial,-1.,v.exact,v.p));
    PetscReal norm=0;PetscCall(VecNorm(v.trial,NORM_INFINITY,&norm));
    PetscCheck(norm<1e-4,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Poisson control optimum mismatch");
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,"Distributed Poisson control: directional gradient error=%g max control error=%g TAO iterations=%d\n",(double)gradient_error,(double)norm,(int)result.iterations));
    PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int status=0;
    try{if(verify())status=1;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';status=1;}
    if(PetscFinalize())status=1;
    return status;
}
