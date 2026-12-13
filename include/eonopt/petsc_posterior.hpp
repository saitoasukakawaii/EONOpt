#pragma once
#ifdef EONOPT_HAS_PETSC
#include "eonopt/petsc_material_identity.hpp"
#include <cstdint>

namespace eonopt {
struct PetscPosteriorAudit {
    unsigned long long solves=0,iterations=0;
    PetscReal max_residual=0.,max_residual_ratio=0.,symmetry_error=0.;
};
namespace posterior_detail {
inline void record(PetscPosteriorAudit& a,const PetscPrecisionAudit& s){
    ++a.solves;a.iterations+=static_cast<unsigned long long>(s.iterations);
    a.max_residual=std::max(a.max_residual,s.residual);
    if(s.tolerance>0)a.max_residual_ratio=std::max(a.max_residual_ratio,s.residual/s.tolerance);
}
inline PetscErrorCode finite(Vec v){
    PetscFunctionBeginUser;PetscReal n;PetscCall(VecNorm(v,NORM_INFINITY,&n));
    PetscCheck(std::isfinite(n),PetscObjectComm((PetscObject)v),PETSC_ERR_FP,"Nonfinite posterior vector");PetscFunctionReturn(0);
}
}
// Hutchinson estimate of diag(H^{-1}), one audited distributed precision
// solve per Rademacher probe. Optional stable IDs make the signs invariant
// to a change of partition; caller guarantees globally unique IDs. Output
// uses O(local_n) work vectors and is published only after every solve
// succeeds. Sampling SE excludes solve/model error. Negative stochastic
// estimates are retained (not clipped or advertised as physical variance).
inline PetscErrorCode spatial_posterior_diagonal(Mat H,Vec estimate,Vec standard_error,
        PetscInt probes,std::uint64_t seed,const PetscPrecisionOptions& options={},
        PetscPosteriorAudit* audit=nullptr,Mat P=nullptr,Mat inverse_pc=nullptr,
        const std::vector<std::int64_t>* stable_ids=nullptr){
    using namespace spatial_detail;
    PetscFunctionBeginUser;
    PetscCheck(H&&estimate&&standard_error&&estimate!=standard_error,PETSC_COMM_SELF,PETSC_ERR_ARG_WRONG,"Missing or aliased posterior diagonal arguments");
    auto comm=PetscObjectComm((PetscObject)H);
    PetscCall(same_layout(estimate,standard_error));PetscCall(square_on(H,estimate));
    PetscInt lo,hi;PetscCall(VecGetOwnershipRange(estimate,&lo,&hi));
    int valid=probes>=2,has=stable_ids?1:0,all_has,min_has;
    if(stable_ids){if(stable_ids->size()!=static_cast<std::size_t>(hi-lo))valid=0;for(auto id:*stable_ids)if(id<0)valid=0;}
    PetscCallMPI(MPI_Allreduce(&has,&all_has,1,MPI_INT,MPI_MAX,comm));PetscCallMPI(MPI_Allreduce(&has,&min_has,1,MPI_INT,MPI_MIN,comm));
    PetscCall(material_id_detail::agree(comm,valid&&all_has==min_has,"Invalid posterior probe count or stable-ID layout"));
    PetscInt a,b;PetscCallMPI(MPI_Allreduce(&probes,&a,1,MPIU_INT,MPI_MIN,comm));PetscCallMPI(MPI_Allreduce(&probes,&b,1,MPIU_INT,MPI_MAX,comm));
    std::uint64_t smin,smax;PetscCallMPI(MPI_Allreduce(&seed,&smin,1,MPI_UINT64_T,MPI_MIN,comm));PetscCallMPI(MPI_Allreduce(&seed,&smax,1,MPI_UINT64_T,MPI_MAX,comm));
    PetscCheck(a==b&&smin==smax,comm,PETSC_ERR_ARG_WRONG,"Rank-inconsistent posterior probes");
    VecWork mean,m2,z,x,sample,delta,work;
    for(auto* v:{&mean,&m2,&z,&x,&sample,&delta,&work})PetscCall(VecDuplicate(estimate,&v->v));
    PetscCall(VecSet(mean.v,0.));PetscCall(VecSet(m2.v,0.));
    PetscPosteriorAudit result;
    for(PetscInt k=0;k<probes;++k){
        const auto key=material_id_detail::mix(seed^material_id_detail::mix(static_cast<std::uint64_t>(k)));
        PetscScalar* v;PetscCall(VecGetArray(z.v,&v));
        for(PetscInt i=lo;i<hi;++i){
            const auto id=stable_ids?static_cast<std::uint64_t>((*stable_ids)[i-lo]):static_cast<std::uint64_t>(i);
            v[i-lo]=(material_id_detail::mix(key^id)&1ULL)?1.:-1.;
        }
        PetscCall(VecRestoreArray(z.v,&v));
        PetscPrecisionAudit one;PetscCall(solve_spatial_precision(H,z.v,x.v,options,&one,P,inverse_pc));posterior_detail::record(result,one);
        PetscCall(VecPointwiseMult(sample.v,z.v,x.v));PetscCall(VecWAXPY(delta.v,-1.,mean.v,sample.v));
        PetscCall(VecAXPY(mean.v,1./(static_cast<double>(k)+1.),delta.v));
        PetscCall(VecWAXPY(work.v,-1.,mean.v,sample.v));PetscCall(VecPointwiseMult(work.v,work.v,delta.v));PetscCall(VecAXPY(m2.v,1.,work.v));
        PetscCall(posterior_detail::finite(mean.v));PetscCall(posterior_detail::finite(m2.v));
    }
    PetscReal min;PetscCall(VecMin(m2.v,nullptr,&min));PetscCheck(min>=0.,comm,PETSC_ERR_FP,"Negative posterior sampling moment");
    PetscCall(VecScale(m2.v,1./static_cast<double>(probes-1)/static_cast<double>(probes)));
    PetscCall(VecSqrtAbs(m2.v));PetscCall(posterior_detail::finite(m2.v));
    PetscCall(VecCopy(mean.v,estimate));PetscCall(VecCopy(m2.v,standard_error));if(audit)*audit=result;
    PetscFunctionReturn(0);
}
// Small output covariance G H^{-1} G^T; all parameter gradients are
// borrowed distributed Vecs. Only the <=256-dimensional output is dense.
// One precision solve per functional; true residual and symmetry audits.
inline PetscErrorCode spatial_posterior_covariance(Mat H,const std::vector<Vec>& gradients,
        std::vector<std::vector<double>>& output,const PetscPrecisionOptions& options={},
        PetscPosteriorAudit* audit=nullptr,Mat P=nullptr,Mat inverse_pc=nullptr,PetscReal symmetry_tolerance=1e-8){
    using namespace spatial_detail;
    PetscFunctionBeginUser;
    PetscCheck(H,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing posterior precision");
    auto comm=PetscObjectComm((PetscObject)H);
    int valid=!gradients.empty()&&gradients.size()<=256&&std::isfinite(symmetry_tolerance)&&symmetry_tolerance>0.;
    for(auto g:gradients)if(!g)valid=0;
    PetscCall(material_id_detail::agree(comm,valid,"Invalid functional covariance gradients"));
    PetscInt n=static_cast<PetscInt>(gradients.size()),lo,hi;
    PetscCallMPI(MPI_Allreduce(&n,&lo,1,MPIU_INT,MPI_MIN,comm));PetscCallMPI(MPI_Allreduce(&n,&hi,1,MPIU_INT,MPI_MAX,comm));
    PetscReal l,h;PetscCallMPI(MPI_Allreduce(&symmetry_tolerance,&l,1,MPIU_REAL,MPI_MIN,comm));PetscCallMPI(MPI_Allreduce(&symmetry_tolerance,&h,1,MPIU_REAL,MPI_MAX,comm));
    PetscCheck(lo==hi&&l==h,comm,PETSC_ERR_ARG_WRONG,"Rank-inconsistent covariance options");
    for(auto g:gradients)PetscCall(same_layout(gradients.front(),g));
    VecWork x;PetscCall(VecDuplicate(gradients.front(),&x.v));
    std::vector<std::vector<double>> cov(n,std::vector<double>(n));PetscPosteriorAudit result;
    for(PetscInt j=0;j<n;++j){
        PetscPrecisionAudit s;PetscCall(solve_spatial_precision(H,gradients[j],x.v,options,&s,P,inverse_pc));posterior_detail::record(result,s);
        for(PetscInt i=0;i<n;++i){PetscScalar a;PetscCall(VecDot(gradients[i],x.v,&a));cov[i][j]=a;
            PetscCheck(std::isfinite(a),comm,PETSC_ERR_FP,"Nonfinite posterior covariance");}
        PetscCheck(cov[j][j]>=0.,comm,PETSC_ERR_FP,"Negative posterior functional variance");
    }
    for(PetscInt i=0;i<n;++i)for(PetscInt j=0;j<i;++j){
        const double a=cov[i][j],b=cov[j][i],scale=std::max({std::abs(a),std::abs(b),std::sqrt(cov[i][i])*std::sqrt(cov[j][j]),1e-300});
        const double error=std::abs(a/scale-b/scale);result.symmetry_error=std::max(result.symmetry_error,error);
        PetscCheck(error<=symmetry_tolerance,comm,PETSC_ERR_FP,"Posterior covariance symmetry gate");
        cov[i][j]=cov[j][i]=.5*a+.5*b;
    }
    output.swap(cov);if(audit)*audit=result;PetscFunctionReturn(0);
}
} // namespace eonopt
#endif
