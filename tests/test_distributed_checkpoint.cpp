#include "eonopt/distributed_checkpoint.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
namespace {
constexpr PetscInt n=8,steps=9,stride=3;
constexpr PetscReal dt=.07;
struct Context{
    KSP k=nullptr;Mat A=nullptr,B=nullptr,Rp=nullptr,S0=nullptr;Vec p=nullptr,rhs=nullptr;
    ~Context(){VecDestroy(&rhs);VecDestroy(&p);KSPDestroy(&k);MatDestroy(&S0);MatDestroy(&Rp);MatDestroy(&B);MatDestroy(&A);}
};
struct Owned { std::vector<Vec> v;~Owned(){for(auto& x:v)VecDestroy(&x);} };
PetscErrorCode build(Mat* a,PetscScalar diag,PetscScalar upper){
    PetscFunctionBeginUser;PetscCall(MatCreateAIJ(PETSC_COMM_WORLD,PETSC_DECIDE,PETSC_DECIDE,n,n,2,nullptr,1,nullptr,a));PetscInt lo,hi;PetscCall(MatGetOwnershipRange(*a,&lo,&hi));
    for(PetscInt i=lo;i<hi;++i){PetscCall(MatSetValue(*a,i,i,diag,INSERT_VALUES));if(i+1<n&&upper!=0)PetscCall(MatSetValue(*a,i,i+1,upper,INSERT_VALUES));}
    PetscCall(MatAssemblyBegin(*a,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(*a,MAT_FINAL_ASSEMBLY));PetscFunctionReturn(0);
}
PetscErrorCode advance(PetscInt,Vec prev,Vec out,void* raw){
    PetscFunctionBeginUser;auto& c=*static_cast<Context*>(raw);
    PetscCall(VecWAXPY(c.rhs,dt,c.p,prev));PetscCall(KSPSolve(c.k,c.rhs,out));KSPConvergedReason reason;PetscCall(KSPGetConvergedReason(c.k,&reason));PetscCheck(reason>0,PETSC_COMM_WORLD,PETSC_ERR_NOT_CONVERGED,"advance failed");PetscFunctionReturn(0);
}
PetscErrorCode linearize(PetscInt k,Vec,Vec current,KSP* A,Mat* B,Mat* Rp,Vec ju,Vec jp,void* raw){
    PetscFunctionBeginUser;auto& c=*static_cast<Context*>(raw);
    *A=c.k;*B=c.B;*Rp=c.Rp;PetscCall(VecCopy(current,ju));PetscCall(VecScale(ju,k==steps?1:dt));PetscCall(VecSet(jp,0));PetscFunctionReturn(0);
}
PetscErrorCode cost(Context& c,Vec p,Vec a,Vec b,PetscReal* out){
    PetscFunctionBeginUser;PetscCall(VecCopy(p,c.p));PetscCall(VecCopy(p,a));PetscCall(VecScale(a,.3));
    PetscScalar pp=0,uu=0;PetscCall(VecDot(p,p,&pp));PetscCall(VecDot(a,a,&uu));*out=.05*PetscRealPart(pp)+.1*PetscRealPart(uu);
    for(PetscInt k=1;k<=steps;++k){PetscCall(advance(k,a,b,&c));PetscCall(VecDot(b,b,&uu));*out+=.5*(k==steps?1:dt)*PetscRealPart(uu);std::swap(a,b);}
    PetscFunctionReturn(0);
}
PetscErrorCode verify(){
    PetscFunctionBeginUser;Context c;Owned v;
    PetscCall(build(&c.A,1.2,-.1));PetscCall(build(&c.B,-1,0));PetscCall(build(&c.Rp,-dt,0));PetscCall(build(&c.S0,.3,0));
    PetscCall(KSPCreate(PETSC_COMM_WORLD,&c.k));PetscCall(KSPSetOperators(c.k,c.A,c.A));PetscCall(KSPSetType(c.k,KSPGMRES));PC pc;PetscCall(KSPGetPC(c.k,&pc));PetscCall(PCSetType(pc,PCNONE));PetscCall(KSPSetTolerances(c.k,1e-13,1e-14,PETSC_DEFAULT,50));
    PetscCall(MatCreateVecs(c.A,&c.p,&c.rhs));v.v.resize(9,nullptr);for(auto& x:v.v)PetscCall(VecDuplicate(c.p,&x));
    Vec p=v.v[0],initial=v.v[1],ju=v.v[2],jp=v.v[3],gradient=v.v[4],direction=v.v[5],trial=v.v[6],a=v.v[7],b=v.v[8];
    PetscInt lo,hi;PetscCall(VecGetOwnershipRange(p,&lo,&hi));for(PetscInt i=lo;i<hi;++i){PetscCall(VecSetValue(p,i,.4+.03*i,INSERT_VALUES));PetscCall(VecSetValue(direction,i,std::cos(double(i)),INSERT_VALUES));}
    for(Vec x:{p,direction}){PetscCall(VecAssemblyBegin(x));PetscCall(VecAssemblyEnd(x));}
    PetscCall(VecCopy(p,c.p));PetscCall(VecCopy(p,initial));PetscCall(VecScale(initial,.3));PetscCall(VecCopy(initial,ju));PetscCall(VecScale(ju,.2));PetscCall(VecCopy(p,jp));PetscCall(VecScale(jp,.1));
    PetscMPIInt rank;PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD,&rank));long long token=0;
    if(rank==0)token=std::chrono::high_resolution_clock::now().time_since_epoch().count();
    PetscCallMPI(MPI_Bcast(&token,1,MPI_LONG_LONG_INT,0,PETSC_COMM_WORLD));
    auto path=std::filesystem::current_path()/("eonopt-checkpoints-"+std::to_string(token));
    const std::string identity="distributed-linear-evolution-v1";
    PetscCall(eonopt::record_distributed_checkpoints(path,identity,initial,steps,stride,advance,&c));
    eonopt::DistributedReplayStats stats;
    PetscCall(eonopt::replay_distributed_adjoint(path,identity,initial,p,steps,stride,c.S0,ju,jp,advance,linearize,&c,gradient,&stats));
    PetscCheck(stats.recomputed_steps==steps&&stats.peak_segment_states==stride+1&&stats.disk_checkpoints==4,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"checkpoint counts");
    PetscCall(VecCopy(gradient,trial));eonopt::HybridReplayStats hybrid;
    PetscCall(eonopt::replay_distributed_adjoint_hybrid(path,identity,initial,p,steps,stride,1,c.S0,ju,jp,advance,linearize,&c,gradient,&hybrid));
    PetscCall(VecAXPY(trial,-1,gradient));PetscReal hybrid_error;PetscCall(VecNorm(trial,NORM_INFINITY,&hybrid_error));
    PetscCheck(hybrid_error<1e-12&&hybrid.reverse_steps==steps&&hybrid.peak_extra_memory_checkpoints<=1&&hybrid.disk_reads==6&&hybrid.recomputed_steps<=18,
        PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Hybrid replay differs from full segment tape");
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,"HYBRID_REPLAY recomputed=%d peak_extra=%d disk_reads=%d gradient_error=%g PASS\n",
        (int)hybrid.recomputed_steps,(int)hybrid.peak_extra_memory_checkpoints,(int)hybrid.disk_reads,(double)hybrid_error));
    PetscScalar slope;PetscCall(VecDot(gradient,direction,&slope));PetscReal plus,minus;const double eps=1e-5;
    PetscCall(VecWAXPY(trial,eps,direction,p));PetscCall(cost(c,trial,a,b,&plus));PetscCall(VecWAXPY(trial,-eps,direction,p));PetscCall(cost(c,trial,a,b,&minus));
    PetscReal err=std::abs((plus-minus)/(2*eps)-PetscRealPart(slope));
    PetscCheck(err<1e-8,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Distributed checkpoint adjoint finite difference mismatch");
    PetscCall(VecCopy(p,c.p));PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler,nullptr));
    auto wrong=eonopt::replay_distributed_adjoint(path,"wrong-identity",initial,p,steps,stride,c.S0,ju,jp,advance,linearize,&c,gradient,&stats);
    PetscCall(PetscPopErrorHandler());PetscCheck(wrong!=0,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"wrong identity accepted");
    if(rank==0){std::ofstream out(path/"step-9.vec",std::ios::binary|std::ios::app);out.put('x');}
    PetscCallMPI(MPI_Barrier(PETSC_COMM_WORLD));PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler,nullptr));
    auto corrupt=eonopt::replay_distributed_adjoint(path,identity,initial,p,steps,stride,c.S0,ju,jp,advance,linearize,&c,gradient,&stats);
    PetscCall(PetscPopErrorHandler());PetscCheck(corrupt!=0,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"corrupt checkpoint accepted");
    PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler,nullptr));
    auto corrupt_hybrid=eonopt::replay_distributed_adjoint_hybrid(path,identity,initial,p,steps,stride,1,c.S0,ju,jp,advance,linearize,&c,gradient,&hybrid);
    PetscCall(PetscPopErrorHandler());PetscCheck(corrupt_hybrid!=0,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"hybrid corrupted checkpoint accepted");
    PetscCallMPI(MPI_Barrier(PETSC_COMM_WORLD));if(rank==0)std::filesystem::remove_all(path);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,"Distributed disk checkpoint/adjoint: gradient error=%g, identity/corruption rejected\n",(double)err));PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=verify()?1:0;if(PetscFinalize())rc=1;return rc;}
