#include "eonopt/petsc_sensitivity.hpp"
#include <cmath>
#include <iostream>
namespace {
PetscErrorCode action(Mat shell,Vec x,Vec y){void* p=nullptr;PetscFunctionBeginUser;PetscCall(MatShellGetContext(shell,&p));PetscCall(MatMult(static_cast<Mat>(p),x,y));PetscFunctionReturn(0);}
PetscErrorCode transpose_action(Mat shell,Vec x,Vec y){void* p=nullptr;PetscFunctionBeginUser;PetscCall(MatShellGetContext(shell,&p));PetscCall(MatMultTranspose(static_cast<Mat>(p),x,y));PetscFunctionReturn(0);}
struct State {
    Mat a=nullptr,b=nullptr,as=nullptr,bs=nullptr;KSP k=nullptr;Vec dp=nullptr,rhs=nullptr,du=nullptr,ju=nullptr,jp=nullptr,l=nullptr,g=nullptr,expected=nullptr;
    ~State(){for(Vec* v:{&expected,&g,&l,&jp,&ju,&du,&rhs,&dp})VecDestroy(v);KSPDestroy(&k);MatDestroy(&bs);MatDestroy(&as);MatDestroy(&b);MatDestroy(&a);}
};
PetscErrorCode set(Vec v,double a,double b){
    PetscFunctionBeginUser;PetscInt lo,hi;PetscCall(VecGetOwnershipRange(v,&lo,&hi));for(PetscInt i=lo;i<hi;++i)PetscCall(VecSetValue(v,i,i==0?a:b,INSERT_VALUES));PetscCall(VecAssemblyBegin(v));PetscCall(VecAssemblyEnd(v));PetscFunctionReturn(0);
}
PetscErrorCode make(Mat* m,Mat* shell,double a,double b,double c,double d){
    PetscFunctionBeginUser;PetscCall(MatCreateAIJ(PETSC_COMM_WORLD,PETSC_DECIDE,PETSC_DECIDE,2,2,2,nullptr,2,nullptr,m));
    PetscInt lo,hi,nr,nc;PetscCall(MatGetOwnershipRange(*m,&lo,&hi));const PetscInt cols[]={0,1};
    for(PetscInt i=lo;i<hi;++i){PetscScalar row[2]={i==0?a:c,i==0?b:d};PetscCall(MatSetValues(*m,1,&i,2,cols,row,INSERT_VALUES));}
    PetscCall(MatAssemblyBegin(*m,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(*m,MAT_FINAL_ASSEMBLY));PetscCall(MatGetLocalSize(*m,&nr,&nc));
    PetscCall(MatCreateShell(PETSC_COMM_WORLD,nr,nc,2,2,*m,shell));
    PetscCall(MatShellSetOperation(*shell,MATOP_MULT,(void(*)(void))action));
    PetscCall(MatShellSetOperation(*shell,MATOP_MULT_TRANSPOSE,(void(*)(void))transpose_action));PetscFunctionReturn(0);
}
PetscErrorCode verify(){
    PetscFunctionBeginUser;State s;PetscCall(make(&s.a,&s.as,2,1,0,3));PetscCall(make(&s.b,&s.bs,1,0,2,1));
    PetscCall(MatCreateVecs(s.a,&s.dp,&s.rhs));for(Vec* v:{&s.du,&s.ju,&s.jp,&s.l,&s.g,&s.expected})PetscCall(VecDuplicate(s.dp,v));
    PetscCall(set(s.dp,.4,-.1));PetscCall(set(s.ju,1,2));PetscCall(set(s.jp,.2,.3));
    PetscCall(KSPCreate(PETSC_COMM_WORLD,&s.k));PetscCall(KSPSetOperators(s.k,s.as,s.as));PetscCall(KSPSetType(s.k,KSPGMRES));
    PC pc;PetscCall(KSPGetPC(s.k,&pc));PetscCall(PCSetType(pc,PCNONE));PetscCall(KSPSetTolerances(s.k,1e-12,1e-13,PETSC_DEFAULT,20));
    PetscCall(eonopt::petsc_tangent_direction(s.k,s.bs,s.dp,s.rhs,s.du));PetscCall(set(s.expected,-1./12.,-7./30.));PetscCall(VecAXPY(s.expected,-1,s.du));PetscReal err;PetscCall(VecNorm(s.expected,NORM_INFINITY,&err));
    PetscCheck(err<1e-10,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"matrix-free tangent mismatch");
    PetscCall(eonopt::petsc_adjoint_gradient(s.k,s.bs,s.ju,s.jp,s.l,s.g));PetscCall(set(s.expected,-1.3,-.2));PetscCall(VecAXPY(s.expected,-1,s.g));PetscCall(VecNorm(s.expected,NORM_INFINITY,&err));
    PetscCheck(err<1e-10,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"matrix-free adjoint mismatch");
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,"Distributed MatShell tangent/adjoint PASS\n"));PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int ret=verify()?1:0;if(PetscFinalize())ret=1;return ret;}
