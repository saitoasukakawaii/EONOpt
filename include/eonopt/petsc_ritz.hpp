#pragma once
#ifdef EONOPT_HAS_PETSC
#include "eonopt/petsc_spatial_precision.hpp"
#include "eonopt/inference.hpp"
#include <cstdint>

namespace eonopt {
// Ordinary symmetric PSD operator (e.g. data-misfit Gauss-Newton Hessian).
// This is NOT a generalized/prior-whitened eigenproblem. The caller owns H,
// and supplies one fixed operator throughout the sketch.
struct PetscRitzOptions {
    PetscInt rank=8,samples=12,power_iterations=1;
    std::uint64_t seed=0;
    double drop_tolerance=1e-12,relative_eigen_tolerance=1e-10;
};
struct PetscRitzResult {
    std::vector<Vec> modes; // owned distributed, normalized Ritz vectors
    Vector eigenvalues,residual_norms;
    PetscInt sampled_rank=0,actions=0;
    PetscRitzResult()=default;
    PetscRitzResult(const PetscRitzResult&)=delete;
    PetscRitzResult& operator=(const PetscRitzResult&)=delete;
    ~PetscRitzResult(){for(auto& v:modes)if(v)VecDestroy(&v);}
};
namespace ritz_detail {
struct Basis {
    std::vector<Vec> v;
    ~Basis(){for(auto& x:v)if(x)VecDestroy(&x);}
};
inline std::uint64_t mix(std::uint64_t z){
    z+=UINT64_C(0x9e3779b97f4a7c15);
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
// Global-index Rademacher probes, independent of MPI partition.
inline PetscErrorCode probe(Vec x,std::uint64_t seed,PetscInt sample){
    PetscFunctionBeginUser;PetscInt lo,hi;PetscCall(VecGetOwnershipRange(x,&lo,&hi));
    PetscScalar* a=nullptr;PetscCall(VecGetArray(x,&a));
    auto key=mix(seed^mix(static_cast<std::uint64_t>(sample)));
    for(PetscInt i=lo;i<hi;++i)a[i-lo]=(mix(key^static_cast<std::uint64_t>(i))&1u)?1.:-1.;
    PetscCall(VecRestoreArray(x,&a));PetscFunctionReturn(0);
}
// Two-pass modified Gram-Schmidt. Drop numerically dependent columns;
// use a shared scale from preorthogonalization norms, not a local norm.
inline PetscErrorCode append(spatial_detail::VecWork& candidate,Basis& basis,
                             PetscReal& scale,double tol){
    PetscFunctionBeginUser;MPI_Comm comm=PetscObjectComm((PetscObject)candidate.v);
    PetscReal n;PetscCall(VecNorm(candidate.v,NORM_2,&n));
    PetscCheck(std::isfinite(n),comm,PETSC_ERR_FP,"Nonfinite Hessian sample");
    scale=std::max(scale,n);
    if(n==0||n<=tol*scale)PetscFunctionReturn(0);
    for(int pass=0;pass<2;++pass)for(auto q:basis.v){
        PetscScalar d;PetscCall(VecDot(q,candidate.v,&d));PetscCall(VecAXPY(candidate.v,-d,q));
    }
    PetscCall(VecNorm(candidate.v,NORM_2,&n));
    PetscCheck(std::isfinite(n),comm,PETSC_ERR_FP,"Nonfinite orthogonalized Hessian sample");
    if(n<=tol*scale)PetscFunctionReturn(0);
    PetscCall(VecScale(candidate.v,1./n));basis.v.push_back(candidate.v);candidate.v=nullptr;
    PetscFunctionReturn(0);
}
}
// Randomized range finding, optional orthonormalized power iteration, and
// Rayleigh-Ritz on a small replicated projected matrix (<=256 columns).
// Large vectors remain distributed; memory O(local_n * samples), not O(n^2).
// Return actual Ritz residuals; a large residual is NOT a convergence claim.
inline PetscErrorCode randomized_psd_ritz(Mat H,const PetscRitzOptions& o,PetscRitzResult* output){
    static_assert(std::is_same<PetscScalar,double>::value,"Ritz sketch requires real double PETSc");
    using namespace spatial_detail;
    PetscFunctionBeginUser;
    PetscCheck(H&&output,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing Ritz operator/output");
    MPI_Comm comm=PetscObjectComm((PetscObject)H);
    PetscCheck(output->modes.empty()&&output->eigenvalues.empty()&&output->residual_norms.empty()&&output->actions==0&&output->sampled_rank==0&&
        o.rank>0&&o.rank<=o.samples&&o.samples<=256&&o.power_iterations>=0&&o.power_iterations<=8&&
        std::isfinite(o.drop_tolerance)&&o.drop_tolerance>0&&o.drop_tolerance<1&&
        std::isfinite(o.relative_eigen_tolerance)&&o.relative_eigen_tolerance>0&&o.relative_eigen_tolerance<1,
        comm,PETSC_ERR_ARG_WRONG,"Invalid Ritz options or nonempty output");
    VecWork x,y;PetscCall(MatCreateVecs(H,&x.v,&y.v));PetscCall(same_layout(x.v,y.v));
    PetscInt n;PetscCall(VecGetSize(x.v,&n));
    PetscCheck(o.samples<=n,comm,PETSC_ERR_ARG_SIZ,"Ritz sample count exceeds operator dimension");
    ritz_detail::Basis basis;PetscReal scale=0;PetscInt actions=0;
    basis.v.reserve(static_cast<std::size_t>(o.samples));
    for(PetscInt j=0;j<o.samples;++j){
        VecWork candidate;PetscCall(VecDuplicate(y.v,&candidate.v));
        PetscCall(ritz_detail::probe(x.v,o.seed,j));PetscCall(MatMult(H,x.v,candidate.v));++actions;
        PetscCall(ritz_detail::append(candidate,basis,scale,o.drop_tolerance));
    }
    for(PetscInt p=0;p<o.power_iterations&&!basis.v.empty();++p){
        ritz_detail::Basis next;next.v.reserve(basis.v.size());scale=0;
        for(auto q:basis.v){
            VecWork candidate;PetscCall(VecDuplicate(y.v,&candidate.v));PetscCall(MatMult(H,q,candidate.v));++actions;
            PetscCall(ritz_detail::append(candidate,next,scale,o.drop_tolerance));
        }
        basis.v.swap(next.v);
    }
    auto k=basis.v.size();
    PetscRitzResult result;result.sampled_rank=static_cast<PetscInt>(k);
    if(k){
        Matrix small(k,Vector(k));double size=0.;
        for(std::size_t j=0;j<k;++j){
            PetscCall(MatMult(H,basis.v[j],y.v));++actions;
            for(std::size_t i=0;i<k;++i){
                PetscScalar z;PetscCall(VecDot(basis.v[i],y.v,&z));
                PetscCheck(std::isfinite(z),comm,PETSC_ERR_FP,"Nonfinite projected Hessian");
                small[i][j]=z;size=std::max(size,std::abs(z));
            }
        }
        for(std::size_t i=0;i<k;++i)for(std::size_t j=0;j<i;++j){
            PetscCheck(std::abs(small[i][j]-small[j][i])<=1e-10*std::max(1e-300,size),
                comm,PETSC_ERR_ARG_WRONG,"Projected operator is not symmetric");
            small[i][j]=small[j][i]=.5*small[i][j]+.5*small[j][i];
        }
        Identifiability spectrum;
        try{spectrum=identify(small,o.relative_eigen_tolerance);}
        catch(const std::exception& e){SETERRQ(comm,PETSC_ERR_ARG_WRONG,"Projected PSD eigensolve: %s",e.what());}
        auto count=std::min(static_cast<std::size_t>(o.rank),spectrum.rank);
        result.modes.reserve(count);result.eigenvalues.reserve(count);result.residual_norms.reserve(count);
        for(std::size_t j=0;j<count;++j){
            VecWork mode;PetscCall(VecDuplicate(x.v,&mode.v));PetscCall(VecSet(mode.v,0.));
            for(std::size_t i=0;i<k;++i)PetscCall(VecAXPY(mode.v,spectrum.eigenvectors[i][j],basis.v[i]));
            PetscReal norm;PetscCall(VecNorm(mode.v,NORM_2,&norm));
            PetscCheck(norm>0&&std::isfinite(norm),comm,PETSC_ERR_FP,"Invalid Ritz vector");
            PetscCall(VecScale(mode.v,1./norm));PetscCall(MatMult(H,mode.v,y.v));++actions;
            const double lambda=spectrum.eigenvalues[j];PetscCall(VecAXPY(y.v,-lambda,mode.v));
            PetscReal residual;PetscCall(VecNorm(y.v,NORM_2,&residual));
            PetscCheck(std::isfinite(residual),comm,PETSC_ERR_FP,"Nonfinite Ritz residual");
            result.eigenvalues.push_back(lambda);result.residual_norms.push_back(residual);
            result.modes.push_back(mode.v);mode.v=nullptr;
        }
    }
    result.actions=actions;
    output->modes.swap(result.modes);output->eigenvalues.swap(result.eigenvalues);output->residual_norms.swap(result.residual_norms);
    output->sampled_rank=result.sampled_rank;output->actions=result.actions;
    PetscFunctionReturn(0);
}
} // namespace eonopt
#endif
