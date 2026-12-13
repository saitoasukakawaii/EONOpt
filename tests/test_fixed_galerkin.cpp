#include "eonopt/petsc_fixed_galerkin.hpp"
#include "eonopt/petsc_implicit_history.hpp"
#include <iostream>
#include <cmath>
namespace{
struct Owner{Mat a=nullptr;KSP k=nullptr;std::vector<Vec> v;~Owner(){if(k)KSPDestroy(&k);for(auto x:v)VecDestroy(&x);if(a)MatDestroy(&a);}};
PetscErrorCode check(){
    PetscFunctionBeginUser;Owner o;constexpr PetscInt n=192;
    PetscCall(MatCreateAIJ(PETSC_COMM_WORLD,PETSC_DECIDE,PETSC_DECIDE,n,n,3,nullptr,1,nullptr,&o.a));
    PetscInt lo,hi;PetscCall(MatGetOwnershipRange(o.a,&lo,&hi));
    // Nonsymmetric, strictly diagonally dominant diffusion/advection block.
    for(PetscInt i=lo;i<hi;++i){PetscCall(MatSetValue(o.a,i,i,2.5,INSERT_VALUES));if(i>0)PetscCall(MatSetValue(o.a,i,i-1,-1.1,INSERT_VALUES));if(i+1<n)PetscCall(MatSetValue(o.a,i,i+1,-.8,INSERT_VALUES));}
    PetscCall(MatAssemblyBegin(o.a,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(o.a,MAT_FINAL_ASSEMBLY));
    eonopt::PetscFixedGalerkin mg;PetscCall(mg.initialize(o.a,12));PetscCheck(mg.levels()>1,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"No actual coarsening");
    PetscCall(KSPCreate(PETSC_COMM_WORLD,&o.k));PetscCall(KSPSetOperators(o.k,o.a,o.a));PetscCall(KSPSetType(o.k,KSPGMRES));
    PetscCall(KSPSetPCSide(o.k,PC_RIGHT));PetscCall(KSPSetNormType(o.k,KSP_NORM_UNPRECONDITIONED));
    PetscCall(KSPSetTolerances(o.k,1e-11,1e-13,PETSC_DEFAULT,250));PetscCall(KSPSetErrorIfNotConverged(o.k,PETSC_TRUE));PC pc=nullptr;PetscCall(KSPGetPC(o.k,&pc));PetscCall(mg.attach(pc));PetscCall(KSPSetUp(o.k));
    o.v.resize(6,nullptr);PetscCall(MatCreateVecs(o.a,&o.v[0],nullptr));for(int i=1;i<6;++i)PetscCall(VecDuplicate(o.v[0],&o.v[i]));
    Vec x=o.v[0],y=o.v[1],a=o.v[2],b=o.v[3],rhs=o.v[4],sol=o.v[5];
    for(PetscInt i=lo;i<hi;++i){PetscCall(VecSetValue(x,i,std::sin(.17*i),INSERT_VALUES));PetscCall(VecSetValue(y,i,std::cos(.11*i),INSERT_VALUES));}
    for(Vec v:{x,y}){PetscCall(VecAssemblyBegin(v));PetscCall(VecAssemblyEnd(v));}
    PetscCall(PCApply(pc,x,a));PetscCall(PCApplyTranspose(pc,y,b));PetscScalar l,r;PetscCall(VecDot(y,a,&l));PetscCall(VecDot(x,b,&r));
    double error=std::abs(PetscRealPart(l-r))/std::max(1.,std::abs(PetscRealPart(l)));PetscCheck(error<1e-11,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Fixed V-cycle transpose mismatch");
    eonopt::PetscTransitionSolveAudit stats;
    PetscCall(MatMult(o.a,x,rhs));PetscCall(eonopt::implicit_detail::solve(o.k,rhs,sol,false,&stats));PetscCall(VecAXPY(sol,-1,x));
    PetscReal f,t;PetscCall(VecNorm(sol,NORM_INFINITY,&f));
    PetscCall(MatMultTranspose(o.a,y,rhs));PetscCall(eonopt::implicit_detail::solve(o.k,rhs,sol,true,&stats));PetscCall(VecAXPY(sol,-1,y));PetscCall(VecNorm(sol,NORM_INFINITY,&t));
    PetscCheck(f<1e-8&&t<1e-8,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Galerkin manufactured solve mismatch");
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,"GALERKIN_TRANSPOSE levels=%d dot=%g forward=%g transpose=%g iterations=%d residual=%g PASS\n",(int)mg.levels(),error,(double)f,(double)t,(int)stats.max_iterations,(double)stats.max_relative_residual));
    // KSP must be destroyed before its borrowed PCSHELL context.
    PetscCall(KSPDestroy(&o.k));PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=check()?1:0;if(PetscFinalize())rc=1;return rc;}
