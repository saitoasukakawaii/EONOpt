#include "eonopt/petsc_ritz.hpp"
#include <array>
#include <iostream>

namespace {
using namespace eonopt;
using namespace eonopt::spatial_detail;
struct LowRank {
    std::array<Vec,3> modes{{nullptr,nullptr,nullptr}};
    std::array<PetscReal,3> weights{{9.,4.,1.}};
    ~LowRank(){for(auto& v:modes)if(v)VecDestroy(&v);}
    static PetscErrorCode multiply(Mat h,Vec x,Vec y){
        PetscFunctionBeginUser;void* raw=nullptr;PetscCall(MatShellGetContext(h,&raw));
        auto& c=*static_cast<LowRank*>(raw);
        PetscCall(VecSet(y,0.));
        for(std::size_t j=0;j<c.modes.size();++j){
            PetscScalar dot;PetscCall(VecDot(c.modes[j],x,&dot));PetscCall(VecAXPY(y,c.weights[j]*dot,c.modes[j]));
        }
        PetscFunctionReturn(0);
    }
};
PetscErrorCode verify(){
    PetscFunctionBeginUser;
    const PetscInt n=24;MPI_Comm comm=PETSC_COMM_WORLD;
    LowRank c;MatWork h;VecWork prototype;
    PetscCall(VecCreateMPI(comm,PETSC_DECIDE,n,&prototype.v));
    for(auto& v:c.modes)PetscCall(VecDuplicate(prototype.v,&v));
    PetscInt lo,hi,np;PetscCall(VecGetOwnershipRange(prototype.v,&lo,&hi));PetscCall(VecGetLocalSize(prototype.v,&np));
    const double theta=2*std::acos(-1.)/n;
    for(PetscInt i=lo;i<hi;++i){
        PetscCall(VecSetValue(c.modes[0],i,1./std::sqrt(double(n)),INSERT_VALUES));
        PetscCall(VecSetValue(c.modes[1],i,std::sqrt(2./n)*std::cos(theta*i),INSERT_VALUES));
        PetscCall(VecSetValue(c.modes[2],i,std::sqrt(2./n)*std::sin(theta*i),INSERT_VALUES));
    }
    for(auto v:c.modes){PetscCall(VecAssemblyBegin(v));PetscCall(VecAssemblyEnd(v));}
    PetscCall(MatCreateShell(comm,np,np,n,n,&c,&h.v));
    PetscCall(MatShellSetOperation(h.v,MATOP_MULT,(void(*)(void))LowRank::multiply));
    PetscRitzOptions o;o.rank=2;o.samples=6;o.power_iterations=1;o.seed=20261213;
    PetscRitzResult result;PetscCall(randomized_psd_ritz(h.v,o,&result));
    PetscCheck(result.sampled_rank==3&&result.eigenvalues.size()==2&&result.actions==14,
        comm,PETSC_ERR_PLIB,"Unexpected numerical rank or action accounting");
    double error=0.,residual=0.,alignment=0.;
    for(std::size_t j=0;j<2;++j){
        error=std::max(error,std::abs(result.eigenvalues[j]-c.weights[j]));
        residual=std::max(residual,result.residual_norms[j]);
        PetscScalar dot;PetscCall(VecDot(result.modes[j],c.modes[j],&dot));
        alignment=std::max(alignment,std::abs(1.-std::abs(dot)));
    }
    PetscScalar orth;PetscCall(VecDot(result.modes[0],result.modes[1],&orth));
    PetscCheck(error<1e-10&&residual<1e-10&&alignment<1e-10&&std::abs(orth)<1e-12,
        comm,PETSC_ERR_PLIB,"Ritz eigenvalue, vector, orthogonality or residual mismatch");

    // Zero operator has no informative modes; do not manufacture vectors.
    c.weights={{0.,0.,0.}};PetscRitzResult zero;PetscCall(randomized_psd_ritz(h.v,o,&zero));
    PetscCheck(zero.modes.empty()&&zero.sampled_rank==0&&zero.actions==o.samples,
        comm,PETSC_ERR_PLIB,"Zero operator handling");
    c.weights={{9.,4.,-1.}};PetscRitzResult indefinite;
    PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler,nullptr));
    auto ierr=randomized_psd_ritz(h.v,o,&indefinite);
    PetscCall(PetscPopErrorHandler());
    PetscCheck(ierr==PETSC_ERR_ARG_WRONG&&indefinite.modes.empty(),
        comm,PETSC_ERR_PLIB,"Indefinite PSD contract not rejected");

    PetscCall(PetscPrintf(comm,"RANDOMIZED_RITZ sampled_rank=%d modes=%d actions=%d eigen_error=%g residual=%g alignment_error=%g PASS\n",
        (int)result.sampled_rank,(int)result.eigenvalues.size(),(int)result.actions,error,residual,alignment));
    PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int rc=1;try{rc=verify()?1:0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
