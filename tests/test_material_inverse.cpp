#include "eonopt/petsc_material_inverse.hpp"
#include <iostream>
using namespace eonopt;
using namespace eonopt::spatial_detail;

namespace {
PetscErrorCode verify(){
    PetscFunctionBeginUser;
    auto comm=PETSC_COMM_WORLD;const PetscInt n=24;
    VecWork p,x,y,z,expected,mean,dir,g,h;
    PetscCall(VecCreateMPI(comm,PETSC_DECIDE,n,&p.v));
    for(auto* v:{&x,&y,&z,&expected,&mean,&dir,&g,&h})PetscCall(VecDuplicate(p.v,&v->v));
    PetscInt lo,hi,np;PetscCall(VecGetOwnershipRange(p.v,&lo,&hi));PetscCall(VecGetLocalSize(p.v,&np));
    // B: periodic convex interpolation. A: rectangular material response
    // with two independent observation rows per material parameter.
    std::vector<SpatialBasisRow> rows;
    for(PetscInt i=lo;i<hi;++i)rows.push_back({{i,.25},{(i+1)%n,.75}});
    MatWork B,A,N,Q;
    PetscCall(create_spatial_basis(p.v,rows,&B.v));
    PetscCall(MatCreateAIJ(comm,2*np,np,2*n,n,2,nullptr,2,nullptr,&A.v));
    PetscCall(MatCreateAIJ(comm,np,np,n,n,2,nullptr,2,nullptr,&N.v));
    for(PetscInt i=lo;i<hi;++i){
        PetscCall(MatSetValue(A.v,2*i,i,2.,INSERT_VALUES));
        PetscCall(MatSetValue(A.v,2*i+1,i,-3.,INSERT_VALUES));
        PetscCall(MatSetValue(N.v,i,i,1.,INSERT_VALUES));
        PetscCall(MatSetValue(N.v,i,(i+1)%n,1.,INSERT_VALUES));
        PetscCall(VecSetValue(p.v,i,std::cos(.2*i),INSERT_VALUES));
        PetscCall(VecSetValue(dir.v,i,std::sin(.3*i),INSERT_VALUES));
    }
    for(Mat a:{A.v,N.v}){PetscCall(MatAssemblyBegin(a,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(a,MAT_FINAL_ASSEMBLY));}
    for(Vec v:{p.v,dir.v}){PetscCall(VecAssemblyBegin(v));PetscCall(VecAssemblyEnd(v));}
    PetscRightComposition composed;PetscCall(composed.initialize(A.v,B.v));
    VecWork response,test,reference;PetscCall(MatCreateVecs(A.v,nullptr,&response.v));
    PetscCall(VecDuplicate(response.v,&test.v));PetscCall(VecDuplicate(response.v,&reference.v));
    PetscInt l,hrow;PetscCall(VecGetOwnershipRange(test.v,&l,&hrow));
    for(PetscInt i=l;i<hrow;++i)PetscCall(VecSetValue(test.v,i,std::sin(.17*i),INSERT_VALUES));
    PetscCall(VecAssemblyBegin(test.v));PetscCall(VecAssemblyEnd(test.v));
    PetscCall(MatMult(composed.get(),p.v,response.v));
    for(PetscInt i=lo;i<hi;++i){
        const double b=.25*std::cos(.2*i)+.75*std::cos(.2*((i+1)%n));
        PetscCall(VecSetValue(reference.v,2*i,2*b,INSERT_VALUES));
        PetscCall(VecSetValue(reference.v,2*i+1,-3*b,INSERT_VALUES));
    }
    PetscCall(VecAssemblyBegin(reference.v));PetscCall(VecAssemblyEnd(reference.v));
    PetscCall(VecAXPY(reference.v,-1.,response.v));PetscReal composition_error;
    PetscCall(VecNorm(reference.v,NORM_INFINITY,&composition_error));
    PetscCall(MatMultTranspose(composed.get(),test.v,x.v));
    PetscScalar a,b;PetscCall(VecDot(response.v,test.v,&a));PetscCall(VecDot(p.v,x.v,&b));
    const double transpose_error=std::abs(a-b)/std::max({1.,std::abs(a),std::abs(b)});
    PetscCheck(composition_error<1e-12&&transpose_error<1e-12,comm,PETSC_ERR_PLIB,"Basis composition analytic/transpose mismatch");

    const double alpha=.3,beta=.7;
    PetscCall(create_incidence_graph_prior(N.v,alpha,beta,&Q.v));
    PetscCall(VecSet(mean.v,.2));PetscQuadraticPrior prior;PetscCall(prior.initialize(Q.v,mean.v));
    PetscCall(VecSet(g.v,0.));PetscReal value=0.;
    PetscCall(prior.add_value_gradient(p.v,&value,g.v));
    // Independent periodic graph stencil: alpha*(p-mean) + beta*(2p-p_prev-p_next).
    for(PetscInt i=lo;i<hi;++i){
        const double center=std::cos(.2*i),left=std::cos(.2*((i+n-1)%n)),right=std::cos(.2*((i+1)%n));
        PetscCall(VecSetValue(expected.v,i,alpha*(center-.2)+beta*(2*center-left-right),INSERT_VALUES));
    }
    PetscCall(VecAssemblyBegin(expected.v));PetscCall(VecAssemblyEnd(expected.v));
    PetscCall(VecWAXPY(z.v,-1.,expected.v,g.v));PetscReal gradient_error;PetscCall(VecNorm(z.v,NORM_INFINITY,&gradient_error));
    PetscCall(VecWAXPY(x.v,-1.,mean.v,p.v));PetscScalar energy;PetscCall(VecDot(x.v,expected.v,&energy));
    PetscCheck(gradient_error<1e-12&&std::abs(value-.5*energy)<1e-12,comm,PETSC_ERR_PLIB,"Graph prior reference");
    PetscCall(VecSet(h.v,0.));PetscCall(prior.add_action(dir.v,h.v));
    const double eps=1e-5;
    PetscCall(VecWAXPY(x.v,eps,dir.v,p.v));PetscCall(VecSet(y.v,0.));PetscReal fp=0.;PetscCall(prior.add_value_gradient(x.v,&fp,y.v));
    PetscCall(VecWAXPY(x.v,-eps,dir.v,p.v));PetscCall(VecSet(z.v,0.));PetscReal fm=0.;PetscCall(prior.add_value_gradient(x.v,&fm,z.v));
    PetscCall(VecAXPY(y.v,-1.,z.v));PetscCall(VecScale(y.v,.5/eps));PetscCall(VecAXPY(y.v,-1.,h.v));
    PetscReal hessian_error;PetscCall(VecNorm(y.v,NORM_INFINITY,&hessian_error));PetscScalar slope;PetscCall(VecDot(g.v,dir.v,&slope));
    PetscCheck(hessian_error<1e-9&&std::abs((fp-fm)/(2*eps)-slope)<1e-8,comm,PETSC_ERR_PLIB,"Graph prior FD");
    PetscCall(prior.diagonal_inverse(dir.v,x.v));PetscCall(VecScale(x.v,alpha+2*beta));PetscCall(VecAXPY(x.v,-1.,dir.v));
    PetscReal pc_error;PetscCall(VecNorm(x.v,NORM_INFINITY,&pc_error));PetscCheck(pc_error<1e-12,comm,PETSC_ERR_PLIB,"Graph prior diagonal inverse");
    PetscCall(PetscPrintf(comm,"MATERIAL_INVERSE_ALGEBRA composition=%g transpose=%g prior_gradient=%g prior_hessian_fd=%g prior_pc=%g PASS\n",
        (double)composition_error,transpose_error,(double)gradient_error,(double)hessian_error,(double)pc_error));
    PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=1;
    try{rc=verify()?1:0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
