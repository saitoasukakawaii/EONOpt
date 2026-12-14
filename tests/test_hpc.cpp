#include "eonopt/hpc_backends.hpp"
#include <iostream>
using namespace eonopt;
void test(bool ok){if(!ok)throw std::runtime_error("backend numerical regression failed");}
#ifdef EONOPT_HAS_PETSC
PetscErrorCode quadratic(Tao,Vec x,PetscReal* f,Vec g,void*) {
    PetscErrorCode err=VecCopy(x,g);if(err)return err;
    err=VecShift(g,-.25);if(err)return err;
    PetscScalar dotval;err=VecDot(g,g,&dotval);if(err)return err;
    *f=.5*PetscRealPart(dotval);return 0;
}
#endif
int main(int argc,char** argv) {
    try{
#ifdef EONOPT_HAS_IPOPT
        ParameterSpace s({{"a",0,1},{"b",0,1}});
        auto r=optimize_ipopt(s,[](const Vector& p){return std::make_pair(Vector{p[0]*p[0]+p[1]*p[1],p[0]+p[1]},Matrix{{2*p[0],2*p[1]},{1,1}});},{.2,.3},{1},{1});
        test(r.optimization.stop==StopReason::converged&&r.max_violation<1e-7&&std::abs(r.optimization.parameters[0]-.5)<1e-5&&std::abs(r.optimization.parameters[1]-.5)<1e-5);
        std::cout<<"Ipopt constrained quadratic PASS\n";
#endif
#ifdef EONOPT_HAS_PAGMO
        ParameterSpace s2({{"a",0,1},{"b",0,1}});
        auto r2=optimize_nsga2(s2,[](const Vector& p){return Vector{p[0]*p[0]+p[1]*p[1],(1-p[0])*(1-p[0])+p[1]*p[1]};},2,40,50,42,2040);
        test(!r2.parameters.empty()&&r2.evaluations<=2040);
        double min0=1,min1=1;for(std::size_t i=0;i<r2.parameters.size();++i){auto x=r2.parameters[i];test(std::abs(r2.objectives[i][0]-x[0]*x[0]-x[1]*x[1])<1e-12);min0=std::min(min0,r2.objectives[i][0]);min1=std::min(min1,r2.objectives[i][1]);}
        test(min0<.02&&min1<.02);std::cout<<"pagmo NSGA-II PASS\n";
#endif
#ifdef EONOPT_HAS_PETSC
        if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
        Vec x=nullptr,lo=nullptr,hi=nullptr;
        PetscErrorCode err=VecCreateMPI(PETSC_COMM_WORLD,PETSC_DECIDE,8,&x);
        if(!err)err=VecDuplicate(x,&lo);
        if(!err)err=VecDuplicate(x,&hi);
        if(!err)err=VecSet(x,.9);
        if(!err)err=VecSet(lo,0);
        if(!err)err=VecSet(hi,1);
        bool ok=false;
        if(!err){
            try{auto r3=optimize_tao(x,lo,hi,quadratic,nullptr);err=VecShift(x,-.25);PetscReal norm=1;if(!err)err=VecNorm(x,NORM_INFINITY,&norm);ok=!err&&r3.reason>0&&norm<1e-6;}
            catch(...){ok=false;}
        }
        VecDestroy(&hi);VecDestroy(&lo);VecDestroy(&x);PetscFinalize();
        test(ok);std::cout<<"PETSc TAO distributed quadratic PASS\n";
#else
        (void)argc;(void)argv;
#endif
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
