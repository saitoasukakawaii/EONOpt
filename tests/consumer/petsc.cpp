#include <eonopt/hpc_backends.hpp>
#include <iostream>
#ifdef EONOPT_HAS_IPOPT
#error "PETSc target leaked serial Ipopt definitions"
#endif
static PetscErrorCode objective(Tao,Vec x,PetscReal* value,Vec g,void*){
    PetscFunctionBeginUser;
    PetscCall(VecCopy(x,g));PetscCall(VecShift(g,-.3));PetscScalar dot;
    PetscCall(VecDot(g,g,&dot));*value=.5*PetscRealPart(dot);PetscFunctionReturn(0);
}
static PetscErrorCode check(){
    PetscFunctionBeginUser;
    PetscMPIInt n;PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD,&n));PetscCheck(n==2,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"two-rank test required");
    Vec x,lo,hi;PetscCall(VecCreateMPI(PETSC_COMM_WORLD,PETSC_DECIDE,8,&x));PetscCall(VecDuplicate(x,&lo));PetscCall(VecDuplicate(x,&hi));
    PetscCall(VecSet(x,.8));PetscCall(VecSet(lo,0));PetscCall(VecSet(hi,1));
    auto r=eonopt::optimize_tao(x,lo,hi,objective,nullptr);
    PetscCall(VecShift(x,-.3));PetscReal error;PetscCall(VecNorm(x,NORM_INFINITY,&error));
    PetscCall(VecDestroy(&hi));PetscCall(VecDestroy(&lo));PetscCall(VecDestroy(&x));
    PetscCheck(r.reason>0&&error<1e-6,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"installed TAO failed");
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,"Installed distributed PETSc PASS\n"));
    PetscFunctionReturn(0);
}
int main(int argc,char** argv){if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=check()?1:0;if(PetscFinalize())rc=1;return rc;}
