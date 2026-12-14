#include "eonopt/petsc_spatial_precision.hpp"
#include <iostream>

namespace {
constexpr PetscInt n=24;
constexpr PetscReal alpha=.3,beta=.7;
using namespace eonopt;
using namespace eonopt::spatial_detail;
PetscErrorCode verify(){
    PetscFunctionBeginUser;
    MPI_Comm comm=PETSC_COMM_WORLD;
    VecWork p,g,expected,x,ones,delta,cell,cell_ref,probe,adjoint;
    MatWork B,M,K,Q,W;
    PetscCall(VecCreateMPI(comm,PETSC_DECIDE,n,&p.v));
    for(auto* v:{&g,&expected,&x,&ones,&delta,&adjoint})PetscCall(VecDuplicate(p.v,&v->v));
    PetscInt lo,hi,np;PetscCall(VecGetOwnershipRange(p.v,&lo,&hi));PetscCall(VecGetLocalSize(p.v,&np));
    std::vector<SpatialBasisRow> rows;
    for(PetscInt i=lo;i<hi;++i){
        rows.push_back({{i,1.}});
        rows.push_back({{i,.25},{(i+1)%n,.75}});
    }
    PetscCall(create_spatial_basis(p.v,rows,&B.v));
    PetscCall(MatCreateVecs(B.v,nullptr,&cell.v));
    PetscCall(VecDuplicate(cell.v,&cell_ref.v));PetscCall(VecDuplicate(cell.v,&probe.v));
    PetscInt cl,ch;PetscCall(VecGetOwnershipRange(cell.v,&cl,&ch));
    PetscCheck(cl==2*lo&&ch==2*hi,comm,PETSC_ERR_PLIB,"Owned material row ordering");
    const double theta=2*std::acos(-1.)/n;
    auto mode=[&](PetscInt i){return std::cos(theta*i)+.4*std::sin(3*theta*i);};
    auto eigenvalue=[&](double t){return 2*(1.625+.375*std::cos(t))+alpha+beta*(2-2*std::cos(t));};
    for(PetscInt i=lo;i<hi;++i){
        PetscCall(VecSetValue(p.v,i,mode(i),INSERT_VALUES));
        PetscCall(VecSetValue(g.v,i,mode(i),INSERT_VALUES));
        PetscCall(VecSetValue(expected.v,i,std::cos(theta*i)/eigenvalue(theta)+.4*std::sin(3*theta*i)/eigenvalue(3*theta),INSERT_VALUES));
        PetscCall(VecSetValue(cell_ref.v,2*i,mode(i),INSERT_VALUES));
        PetscCall(VecSetValue(cell_ref.v,2*i+1,.25*mode(i)+.75*mode((i+1)%n),INSERT_VALUES));
    }
    for(PetscInt i=cl;i<ch;++i)PetscCall(VecSetValue(probe.v,i,std::sin(.19*i),INSERT_VALUES));
    for(Vec v:{p.v,g.v,expected.v,cell_ref.v,probe.v}){PetscCall(VecAssemblyBegin(v));PetscCall(VecAssemblyEnd(v));}
    PetscCall(MatMult(B.v,p.v,cell.v));PetscCall(VecAXPY(cell_ref.v,-1.,cell.v));
    PetscReal map_error;PetscCall(VecNorm(cell_ref.v,NORM_INFINITY,&map_error));
    PetscCheck(map_error<1e-13,comm,PETSC_ERR_PLIB,"Spatial interpolation mismatch");
    PetscCall(MatMultTranspose(B.v,probe.v,adjoint.v));
    PetscScalar l,r;PetscCall(VecDot(probe.v,cell.v,&l));PetscCall(VecDot(adjoint.v,p.v,&r));
    PetscReal dot_error=std::abs(l-r)/std::max({1.,std::abs(l),std::abs(r)});
    PetscCheck(dot_error<1e-13,comm,PETSC_ERR_PLIB,"Spatial basis transpose mismatch");
    PetscCall(VecSet(ones.v,1.));PetscCall(MatMult(B.v,ones.v,cell.v));PetscCall(VecShift(cell.v,-1.));
    PetscReal constant_error;PetscCall(VecNorm(cell.v,NORM_INFINITY,&constant_error));
    PetscCheck(constant_error<1e-13,comm,PETSC_ERR_PLIB,"Spatial basis constant preservation");

    // Independent periodic unit-mass/stiffness stencil. The exact Fourier
    // eigenvalues below do not use the production precision multiplication.
    PetscCall(MatCreateAIJ(comm,np,np,n,n,1,nullptr,0,nullptr,&M.v));
    PetscCall(MatCreateAIJ(comm,np,np,n,n,3,nullptr,2,nullptr,&K.v));
    PetscCall(MatCreateAIJ(comm,2*np,2*np,2*n,2*n,1,nullptr,0,nullptr,&W.v));
    for(PetscInt i=lo;i<hi;++i){
        PetscCall(MatSetValue(M.v,i,i,1.,INSERT_VALUES));
        PetscCall(MatSetValue(K.v,i,i,2.,INSERT_VALUES));
        PetscCall(MatSetValue(K.v,i,(i+n-1)%n,-1.,INSERT_VALUES));
        PetscCall(MatSetValue(K.v,i,(i+1)%n,-1.,INSERT_VALUES));
    }
    for(PetscInt i=cl;i<ch;++i)PetscCall(MatSetValue(W.v,i,i,2.,INSERT_VALUES));
    for(Mat a:{M.v,K.v,W.v}){PetscCall(MatAssemblyBegin(a,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(a,MAT_FINAL_ASSEMBLY));}
    PetscCall(create_spatial_prior(M.v,K.v,alpha,beta,&Q.v));
    PetscCall(MatMult(Q.v,ones.v,delta.v));PetscCall(VecShift(delta.v,-alpha));
    PetscReal prior_error;PetscCall(VecNorm(delta.v,NORM_INFINITY,&prior_error));
    PetscCheck(prior_error<1e-13,comm,PETSC_ERR_PLIB,"Prior constant mode mismatch");

    PetscSpatialPrecision H;PetscCall(H.initialize(B.v,W.v,Q.v));
    PetscCall(MatMult(H.get(),expected.v,x.v));PetscCall(VecAXPY(x.v,-1.,g.v));
    PetscReal action_error;PetscCall(VecNorm(x.v,NORM_INFINITY,&action_error));
    PetscCheck(action_error<1e-12,comm,PETSC_ERR_PLIB,"Precision action differs from Fourier reference");
    PetscPrecisionOptions opts;opts.rtol=1e-10;opts.max_iterations=100;
    PetscPrecisionAudit audit;PetscReal variance=-1.;
    PetscCall(spatial_functional_variance(H.get(),g.v,x.v,&variance,opts,&audit,Q.v));
    PetscCall(VecWAXPY(delta.v,-1.,expected.v,x.v));
    PetscReal solution_error;PetscCall(VecNorm(delta.v,NORM_INFINITY,&solution_error));
    PetscScalar expected_var;PetscCall(VecDot(g.v,expected.v,&expected_var));
    PetscReal var_error=std::abs(variance-expected_var)/expected_var;
    PetscCheck(audit.reason>0&&audit.residual<=audit.tolerance&&solution_error<1e-10&&var_error<1e-10,
        comm,PETSC_ERR_PLIB,"Distributed precision solution/variance mismatch");
    PetscCall(MatMultTranspose(H.get(),p.v,x.v));PetscCall(MatMult(H.get(),p.v,delta.v));
    PetscCall(VecAXPY(x.v,-1.,delta.v));PetscReal sym_error;PetscCall(VecNorm(x.v,NORM_INFINITY,&sym_error));
    PetscCheck(sym_error<1e-13,comm,PETSC_ERR_PLIB,"Precision transpose action differs");

    // Failure on a single rank must be reported collectively, before assembly.
    int rank;PetscCallMPI(MPI_Comm_rank(comm,&rank));
    auto invalid=rows;if(rank==0)invalid[0]={{0,.5},{0,.5}};
    MatWork rejected;PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler,nullptr));
    auto ierr=create_spatial_basis(p.v,invalid,&rejected.v);
    PetscCall(PetscPopErrorHandler());
    PetscCheck(ierr==PETSC_ERR_ARG_WRONG&&!rejected.v,comm,PETSC_ERR_PLIB,"Invalid spatial basis was not rejected");
    opts.max_iterations=1;variance=-123.;
    PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler,nullptr));
    ierr=spatial_functional_variance(H.get(),g.v,x.v,&variance,opts,nullptr,Q.v);
    PetscCall(PetscPopErrorHandler());
    PetscCheck(ierr==PETSC_ERR_NOT_CONVERGED&&variance==-123.,comm,PETSC_ERR_PLIB,"Unconverged variance was published");

    PetscCall(PetscPrintf(comm,"SPATIAL_PRECISION controls=%d map_error=%g dot_error=%g prior_error=%g action_error=%g solution_error=%g variance_relative=%g true_residual=%g iterations=%d PASS\n",
        (int)n,(double)map_error,(double)dot_error,(double)prior_error,(double)action_error,(double)solution_error,(double)var_error,(double)audit.residual,(int)audit.iterations));
    PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int rc=1;try{rc=verify()?1:0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
