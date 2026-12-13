#include "eonopt/petsc_field_inverse.hpp"
#include "eonopt/hpc_backends.hpp"
#include <iostream>
#include <cmath>
namespace{
constexpr PetscInt n=48;
struct Problem{
    Mat A=nullptr,L=nullptr,Q=nullptr;KSP k=nullptr;Vec f=nullptr,u=nullptr,target=nullptr,mean=nullptr,lambda=nullptr;
    ~Problem(){for(auto* x:{&f,&u,&target,&mean,&lambda})if(*x)VecDestroy(x);if(k)KSPDestroy(&k);for(auto* m:{&A,&L,&Q})if(*m)MatDestroy(m);}
};
struct Work{std::vector<Vec> v;~Work(){for(auto& x:v)VecDestroy(&x);}};
PetscErrorCode forward(Problem& c,Vec p){
    PetscFunctionBeginUser;PetscCall(MatCopy(c.L,c.A,SAME_NONZERO_PATTERN));PetscCall(MatDiagonalSet(c.A,p,ADD_VALUES));
    PetscCall(KSPSetOperators(c.k,c.A,c.A));PetscCall(KSPSolve(c.k,c.f,c.u));PetscCall(eonopt::implicit_detail::check_solve(c.k));PetscFunctionReturn(0);
}
PetscErrorCode objective(Tao,Vec p,PetscReal* f,Vec g,void* raw){
    PetscFunctionBeginUser;auto& c=*static_cast<Problem*>(raw);PetscCall(forward(c,p));
    PetscCall(eonopt::reaction_field_value_gradient(c.k,c.u,p,c.target,c.mean,nullptr,c.Q,c.lambda,g,f));PetscFunctionReturn(0);
}
PetscErrorCode verify(){
    PetscFunctionBeginUser;Problem c;Work w;
    PetscCall(MatCreateAIJ(PETSC_COMM_WORLD,PETSC_DECIDE,PETSC_DECIDE,n,n,3,nullptr,1,nullptr,&c.L));
    PetscCall(MatCreateAIJ(PETSC_COMM_WORLD,PETSC_DECIDE,PETSC_DECIDE,n,n,3,nullptr,1,nullptr,&c.Q));
    PetscInt lo,hi;PetscCall(MatGetOwnershipRange(c.L,&lo,&hi));
    for(PetscInt i=lo;i<hi;++i){
        PetscCall(MatSetValue(c.L,i,i,.8,INSERT_VALUES));
        PetscCall(MatSetValue(c.Q,i,i,1e-6+1e-4*((i>0)+(i+1<n)),INSERT_VALUES));
        if(i>0){PetscCall(MatSetValue(c.L,i,i-1,-.4,INSERT_VALUES));PetscCall(MatSetValue(c.Q,i,i-1,-1e-4,INSERT_VALUES));}
        if(i+1<n){PetscCall(MatSetValue(c.L,i,i+1,-.4,INSERT_VALUES));PetscCall(MatSetValue(c.Q,i,i+1,-1e-4,INSERT_VALUES));}
    }
    for(Mat m:{c.L,c.Q}){PetscCall(MatAssemblyBegin(m,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(m,MAT_FINAL_ASSEMBLY));PetscCall(MatSetOption(m,MAT_SYMMETRIC,PETSC_TRUE));}
    PetscCall(MatDuplicate(c.L,MAT_COPY_VALUES,&c.A));PetscCall(MatSetOption(c.A,MAT_SYMMETRIC,PETSC_TRUE));
    PetscCall(MatCreateVecs(c.A,&c.f,&c.u));for(auto* v:{&c.target,&c.mean,&c.lambda})PetscCall(VecDuplicate(c.u,v));
    PetscCall(VecSet(c.f,1.));PetscCall(VecSet(c.mean,1.3));
    PetscCall(KSPCreate(PETSC_COMM_WORLD,&c.k));PetscCall(KSPSetType(c.k,KSPCG));PC pc;PetscCall(KSPGetPC(c.k,&pc));PetscCall(PCSetType(pc,PCJACOBI));
    PetscCall(KSPSetTolerances(c.k,1e-13,1e-14,PETSC_DEFAULT,200));PetscCall(KSPSetErrorIfNotConverged(c.k,PETSC_TRUE));
    w.v.resize(10,nullptr);for(auto& v:w.v)PetscCall(VecDuplicate(c.u,&v));
    Vec truth=w.v[0],p=w.v[1],direction=w.v[2],g=w.v[3],h=w.v[4],gp=w.v[5],gm=w.v[6],trial=w.v[7],lower=w.v[8],upper=w.v[9];
    for(PetscInt i=lo;i<hi;++i){PetscCall(VecSetValue(truth,i,1.3+.25*std::sin(2*std::acos(-1.)*(i+.5)/n),INSERT_VALUES));PetscCall(VecSetValue(direction,i,std::cos(.21*i),INSERT_VALUES));}
    for(Vec v:{truth,direction}){PetscCall(VecAssemblyBegin(v));PetscCall(VecAssemblyEnd(v));}
    PetscCall(forward(c,truth));PetscCall(VecCopy(c.u,c.target));PetscCall(VecSet(p,1.6));PetscCall(VecSet(lower,.7));PetscCall(VecSet(upper,2.1));
    PetscReal initial,fp,fm;PetscCall(objective(nullptr,p,&initial,g,&c));PetscScalar slope;PetscCall(VecDot(g,direction,&slope));
    PetscCall(eonopt::reaction_field_hessian_action(c.k,c.u,c.lambda,direction,nullptr,c.Q,h,false));
    // Independent nonlinear gradient differences, not a difference of H*v.
    const double eps=1e-5;PetscCall(VecWAXPY(trial,eps,direction,p));PetscCall(objective(nullptr,trial,&fp,gp,&c));
    PetscCall(VecWAXPY(trial,-eps,direction,p));PetscCall(objective(nullptr,trial,&fm,gm,&c));
    PetscReal ge=std::abs((fp-fm)/(2*eps)-PetscRealPart(slope));PetscCall(VecAXPY(gp,-1.,gm));PetscCall(VecScale(gp,.5/eps));PetscCall(VecAXPY(gp,-1.,h));PetscReal he;PetscCall(VecNorm(gp,NORM_INFINITY,&he));
    PetscCheck(ge<1e-8&&he<1e-8,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Coefficient field gradient/Hessian FD mismatch");
    PetscCall(objective(nullptr,p,&initial,g,&c));PetscCall(eonopt::reaction_field_hessian_action(c.k,c.u,c.lambda,direction,nullptr,c.Q,h,true));
    PetscScalar quadratic;PetscCall(VecDot(direction,h,&quadratic));PetscCheck(PetscRealPart(quadratic)>0,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Gauss Newton curvature nonpositive");
    auto result=eonopt::optimize_tao(p,lower,upper,objective,&c,500,150);
    PetscCall(VecWAXPY(trial,-1.,truth,p));PetscReal error;PetscCall(VecNorm(trial,NORM_INFINITY,&error));
    PetscCheck(result.reason>0&&error<.002&&result.objective<initial*1e-3,PETSC_COMM_WORLD,PETSC_ERR_PLIB,"Spatial coefficient inverse failed");
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,"FIELD_INVERSE controls=%d gradient_fd=%g hessian_fd=%g max_coefficient_error=%g J0=%g J=%g iterations=%d PASS\n",
        (int)n,(double)ge,(double)he,(double)error,(double)initial,(double)result.objective,(int)result.iterations));
    PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=1;try{rc=verify()?1:0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';}if(PetscFinalize())rc=1;return rc;}
