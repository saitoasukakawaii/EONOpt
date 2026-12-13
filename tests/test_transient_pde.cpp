#include "eonopt/petsc_history.hpp"
#include "eonopt/hpc_backends.hpp"
#include <cmath>
#include <iostream>
namespace {
constexpr PetscInt n=256,N=12;
constexpr double h=.04,alpha=.004;
struct Problem{
    Vec p=nullptr,target=nullptr,ju0=nullptr,jp0=nullptr,rhs=nullptr;
    Mat A[2]{},B[2]{},C=nullptr,Rp=nullptr;
    KSP ksp[2]{};
    double bscale[2]{-1./h,-2./h},cscale=.5/h,pscale=-1.;
    std::vector<Vec> states;
    ~Problem(){for(auto& v:states)VecDestroy(&v);VecDestroy(&rhs);VecDestroy(&jp0);VecDestroy(&ju0);VecDestroy(&target);VecDestroy(&p);for(auto& k:ksp)KSPDestroy(&k);for(auto& m:A)MatDestroy(&m);for(auto& m:B)MatDestroy(&m);MatDestroy(&C);MatDestroy(&Rp);}
};
PetscErrorCode scaling(Mat a,Vec x,Vec y){
    PetscFunctionBeginUser;void* ptr;PetscCall(MatShellGetContext(a,&ptr));PetscCall(VecCopy(x,y));PetscCall(VecScale(y,*static_cast<double*>(ptr)));PetscFunctionReturn(0);
}
PetscErrorCode shell(Vec v,double* scale,Mat* out){
    PetscFunctionBeginUser;PetscInt local,size;PetscCall(VecGetLocalSize(v,&local));PetscCall(VecGetSize(v,&size));
    PetscCall(MatCreateShell(PETSC_COMM_WORLD,local,local,size,size,scale,out));PetscCall(MatShellSetOperation(*out,MATOP_MULT,(void(*)(void))scaling));PetscCall(MatShellSetOperation(*out,MATOP_MULT_TRANSPOSE,(void(*)(void))scaling));PetscFunctionReturn(0);
}
PetscErrorCode setup(Problem& q){
    PetscFunctionBeginUser;
    PetscCall(VecCreateMPI(PETSC_COMM_WORLD,PETSC_DECIDE,n,&q.p));PetscCall(VecDuplicate(q.p,&q.target));PetscCall(VecDuplicate(q.p,&q.ju0));PetscCall(VecDuplicate(q.p,&q.jp0));PetscCall(VecDuplicate(q.p,&q.rhs));
    PetscCall(VecSet(q.ju0,0));PetscCall(VecSet(q.jp0,0));
    q.states.resize(N+1,nullptr);for(auto& v:q.states)PetscCall(VecDuplicate(q.p,&v));
    PetscInt lo,hi;PetscCall(VecGetOwnershipRange(q.p,&lo,&hi));
    double inv=(n+1.)*(n+1.);
    for(int s=0;s<2;++s){
        PetscCall(MatCreateAIJ(PETSC_COMM_WORLD,PETSC_DECIDE,PETSC_DECIDE,n,n,3,nullptr,1,nullptr,&q.A[s]));
        for(PetscInt i=lo;i<hi;++i){PetscCall(MatSetValue(q.A[s],i,i,2*inv+(s?1.5:1.)/h,INSERT_VALUES));if(i>0)PetscCall(MatSetValue(q.A[s],i,i-1,-inv,INSERT_VALUES));if(i+1<n)PetscCall(MatSetValue(q.A[s],i,i+1,-inv,INSERT_VALUES));}
        PetscCall(MatAssemblyBegin(q.A[s],MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(q.A[s],MAT_FINAL_ASSEMBLY));PetscCall(MatSetOption(q.A[s],MAT_SYMMETRIC,PETSC_TRUE));
        PetscCall(KSPCreate(PETSC_COMM_WORLD,&q.ksp[s]));PetscCall(KSPSetOperators(q.ksp[s],q.A[s],q.A[s]));PetscCall(KSPSetType(q.ksp[s],KSPCG));PC pc;PetscCall(KSPGetPC(q.ksp[s],&pc));PetscCall(PCSetType(pc,PCJACOBI));PetscCall(KSPSetTolerances(q.ksp[s],1e-12,1e-13,PETSC_DEFAULT,1000));PetscCall(KSPSetErrorIfNotConverged(q.ksp[s],PETSC_TRUE));PetscCall(shell(q.p,&q.bscale[s],&q.B[s]));
    }
    PetscCall(shell(q.p,&q.cscale,&q.C));PetscCall(shell(q.p,&q.pscale,&q.Rp));
    for(PetscInt i=lo;i<hi;++i)PetscCall(VecSetValue(q.target,i,.1*std::sin(std::acos(-1.)*(i+1)/(n+1.)),INSERT_VALUES));
    PetscCall(VecAssemblyBegin(q.target));PetscCall(VecAssemblyEnd(q.target));PetscFunctionReturn(0);
}
PetscErrorCode forward(Problem& q,Vec p,PetscReal* f){
    PetscFunctionBeginUser;PetscCall(VecSet(q.states[0],0));PetscCall(VecCopy(p,q.p));
    for(PetscInt k=1;k<=N;++k){
        PetscCall(VecCopy(p,q.rhs));PetscCall(VecAXPY(q.rhs,k==1?1./h:2./h,q.states[k-1]));if(k>1)PetscCall(VecAXPY(q.rhs,-.5/h,q.states[k-2]));
        PetscCall(KSPSolve(q.ksp[k>1],q.rhs,q.states[k]));
    }
    PetscCall(VecWAXPY(q.rhs,-1.,q.target,q.states[N]));PetscScalar rr,pp;PetscCall(VecDot(q.rhs,q.rhs,&rr));PetscCall(VecDot(p,p,&pp));*f=.5*(PetscRealPart(rr)+alpha*PetscRealPart(pp));PetscFunctionReturn(0);
}
PetscErrorCode provider(PetscInt k,KSP* a,std::vector<Mat>* b,Mat* rp,Vec ju,Vec jp,void* raw){
    PetscFunctionBeginUser;auto& q=*static_cast<Problem*>(raw);*a=q.ksp[k>1];*rp=q.Rp;*b={q.B[k>1]};if(k>1)b->push_back(q.C);
    if(k==N){PetscCall(VecWAXPY(ju,-1.,q.target,q.states[N]));PetscCall(VecCopy(q.p,jp));PetscCall(VecScale(jp,alpha));}
    PetscFunctionReturn(0);
}
PetscErrorCode objective(Tao,Vec p,PetscReal* f,Vec g,void* raw){
    PetscFunctionBeginUser;auto& q=*static_cast<Problem*>(raw);PetscCall(forward(q,p,f));
    PetscCall(eonopt::petsc_history_adjoint(q.p,q.p,N,2,nullptr,q.ju0,q.jp0,provider,&q,g));PetscFunctionReturn(0);
}
struct Work{std::vector<Vec> v;~Work(){for(auto& x:v)VecDestroy(&x);}};
PetscErrorCode verify(){
    PetscFunctionBeginUser;Problem q;PetscCall(setup(q));Work w;w.v.resize(7,nullptr);for(auto& v:w.v)PetscCall(VecDuplicate(q.p,&v));
    Vec p=w.v[0],g=w.v[1],d=w.v[2],trial=w.v[3],lo=w.v[4],hi=w.v[5],exact=w.v[6];
    PetscCall(VecSet(p,.35));PetscCall(VecSet(lo,0));PetscCall(VecSet(hi,2));
    PetscInt l,u;PetscCall(VecGetOwnershipRange(p,&l,&u));for(PetscInt i=l;i<u;++i)PetscCall(VecSetValue(d,i,std::cos(.07*i),INSERT_VALUES));PetscCall(VecAssemblyBegin(d));PetscCall(VecAssemblyEnd(d));
    PetscReal f,tan,fp,fm;PetscCall(objective(nullptr,p,&f,g,&q));PetscCall(eonopt::petsc_history_tangent(q.p,q.p,N,2,nullptr,q.ju0,q.jp0,d,provider,&q,&tan));PetscScalar adj;PetscCall(VecDot(g,d,&adj));
    const double eps=1e-5;PetscCall(VecWAXPY(trial,eps,d,p));PetscCall(forward(q,trial,&fp));PetscCall(VecWAXPY(trial,-eps,d,p));PetscCall(forward(q,trial,&fm));
    PetscCheck(std::abs(tan-PetscRealPart(adj))<1e-8&&std::abs(tan-(fp-fm)/(2*eps))<1e-7,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"BDF2 distributed tangent/adjoint mismatch");
    // Independent discrete eigenmode response: A is Laplacian plus BDF
    // coefficient. With zero initial state, u_N = transfer * p in mode 1.
    const double eig=4*(n+1.)*(n+1.)*std::pow(std::sin(std::acos(-1.)/(2*(n+1.))),2);
    double previous=1/(1/h+eig),older=0;
    for(PetscInt k=2;k<=N;++k){double next=(1+2*previous/h-.5*older/h)/(1.5/h+eig);older=previous;previous=next;}
    const double gain=previous*.1/(previous*previous+alpha);
    PetscCall(VecCopy(q.target,exact));PetscCall(VecScale(exact,gain/.1));
    auto result=eonopt::optimize_tao(p,lo,hi,objective,&q,1000,200);
    PetscCall(VecAXPY(exact,-1,p));PetscReal error;PetscCall(VecNorm(exact,NORM_INFINITY,&error));
    PetscCheck(result.reason>0&&error<3e-4,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Transient PDE inverse optimum mismatch");
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,"256 controls, 12 BDF2 steps, matrix-free history/parameter actions; tangent/adjoint/FD PASS; max control error=%g, TAO iterations=%d\n",(double)error,(int)result.iterations));
    PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=1;try{rc=verify()?1:0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';}if(PetscFinalize())rc=1;return rc;}
