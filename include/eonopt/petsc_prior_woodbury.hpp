#pragma once
#ifdef EONOPT_HAS_PETSC
#include "eonopt/petsc_spatial_precision.hpp"

namespace eonopt {
// Fixed SPD inverse-prior operator S (e.g. exact Q^{-1}, or a fixed
// symmetric positive approximate inverse). For V=U sqrt(lambda), apply
// S-S V (I+V^T S V)^{-1} V^T S. When S=Q^{-1}, this is exactly
// (Q+V V^T)^{-1}. No factorization of a global dense matrix and no
// global Vec gather. Columns need not be orthogonal. This is not a
// generalized eigensolver; caller supplies the low-rank curvature modes.
// The inverse-prior Mat must remain a FIXED linear SPD map; an adaptively
// stopped inner iterative solve generally does not satisfy that contract.
class PetscPriorWoodburyInverse {
    Mat inverse_=nullptr,shell_=nullptr;
    std::vector<Vec> weighted_;
    std::vector<std::vector<double>> lower_;
    static PetscErrorCode apply(Mat shell,Vec x,Vec y){
        PetscFunctionBeginUser;void* raw=nullptr;PetscCall(MatShellGetContext(shell,&raw));
        const auto& c=*static_cast<PetscPriorWoodburyInverse*>(raw);auto comm=PetscObjectComm((PetscObject)shell);
        PetscCheck(x!=y,comm,PETSC_ERR_ARG_WRONG,"Aliased Woodbury inverse");
        PetscCall(MatMult(c.inverse_,x,y));
        std::vector<PetscScalar> a(c.weighted_.size());
        if(!a.empty())PetscCall(VecMDot(x,static_cast<PetscInt>(a.size()),c.weighted_.data(),a.data()));
        for(std::size_t i=0;i<a.size();++i){for(std::size_t j=0;j<i;++j)a[i]-=c.lower_[i][j]*a[j];a[i]/=c.lower_[i][i];}
        for(std::size_t i=a.size();i-->0;){for(std::size_t j=i+1;j<a.size();++j)a[i]-=c.lower_[j][i]*a[j];a[i]/=c.lower_[i][i];}
        for(std::size_t i=0;i<a.size();++i){
            PetscCheck(std::isfinite(a[i]),comm,PETSC_ERR_FP,"Nonfinite Woodbury correction");
            PetscCall(VecAXPY(y,-a[i],c.weighted_[i]));
        }
        PetscReal norm;PetscCall(VecNorm(y,NORM_INFINITY,&norm));PetscCheck(std::isfinite(norm),comm,PETSC_ERR_FP,"Nonfinite Woodbury inverse output");
        PetscFunctionReturn(0);
    }
public:
    PetscPriorWoodburyInverse()=default;
    PetscPriorWoodburyInverse(const PetscPriorWoodburyInverse&)=delete;
    PetscPriorWoodburyInverse& operator=(const PetscPriorWoodburyInverse&)=delete;
    ~PetscPriorWoodburyInverse(){if(shell_)MatDestroy(&shell_);for(auto& v:weighted_)if(v)VecDestroy(&v);}
    Mat get()const noexcept{return shell_;}
    PetscErrorCode initialize(Mat S,const std::vector<Vec>& modes,const std::vector<PetscReal>& lambda,
            PetscReal symmetry_tolerance=1e-10){
        static_assert(std::is_same<PetscScalar,double>::value,"Woodbury inverse requires real double PETSc");
        using namespace spatial_detail;
        PetscFunctionBeginUser;
        PetscCheck(S,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing inverse prior");
        auto comm=PetscObjectComm((PetscObject)S);
        VecWork layout,range;PetscCall(MatCreateVecs(S,&layout.v,&range.v));PetscCall(same_layout(layout.v,range.v));
        PetscInt n,np;PetscCall(VecGetSize(layout.v,&n));PetscCall(VecGetLocalSize(layout.v,&np));
        int valid=!shell_&&!inverse_&&weighted_.empty()&&n>0&&modes.size()==lambda.size()&&modes.size()<=256&&
            std::isfinite(symmetry_tolerance)&&symmetry_tolerance>0&&symmetry_tolerance<1,all;
        for(auto v:modes)if(!v)valid=0;
        for(auto v:lambda)if(!std::isfinite(v)||v<0)valid=0;
        PetscCallMPI(MPI_Allreduce(&valid,&all,1,MPI_INT,MPI_MIN,comm));
        PetscCheck(all,comm,PETSC_ERR_ARG_WRONG,"Invalid Woodbury setup");
        PetscInt k=static_cast<PetscInt>(modes.size()),lo,hi;
        PetscCallMPI(MPI_Allreduce(&k,&lo,1,MPIU_INT,MPI_MIN,comm));PetscCallMPI(MPI_Allreduce(&k,&hi,1,MPIU_INT,MPI_MAX,comm));
        PetscCheck(lo==hi,comm,PETSC_ERR_ARG_WRONG,"Rank-inconsistent mode count");
        auto consistent=[&](PetscReal a)->PetscErrorCode{
            PetscReal l,h;PetscCallMPI(MPI_Allreduce(&a,&l,1,MPIU_REAL,MPI_MIN,comm));PetscCallMPI(MPI_Allreduce(&a,&h,1,MPIU_REAL,MPI_MAX,comm));
            PetscCheck(l==h,comm,PETSC_ERR_ARG_WRONG,"Rank-inconsistent Woodbury metadata");return 0;
        };
        PetscCall(consistent(symmetry_tolerance));
        std::vector<double> scale(lambda.size());
        weighted_.resize(lambda.size(),nullptr);
        for(std::size_t j=0;j<lambda.size();++j){
            PetscCall(consistent(lambda[j]));PetscCall(same_layout(layout.v,modes[j]));
            PetscReal norm;PetscCall(VecNorm(modes[j],NORM_2,&norm));PetscCheck(std::isfinite(norm),comm,PETSC_ERR_FP,"Nonfinite Woodbury mode");
            scale[j]=std::sqrt(lambda[j]);
            PetscCall(VecDuplicate(layout.v,&weighted_[j]));PetscCall(MatMult(S,modes[j],weighted_[j]));
            PetscCall(VecScale(weighted_[j],scale[j]));
        }
        std::vector<std::vector<double>> gram(lambda.size(),std::vector<double>(lambda.size()));
        for(std::size_t i=0;i<lambda.size();++i)for(std::size_t j=0;j<lambda.size();++j){
            PetscScalar d;PetscCall(VecDot(modes[i],weighted_[j],&d));gram[i][j]=scale[i]*d;
            PetscCheck(std::isfinite(gram[i][j]),comm,PETSC_ERR_FP,"Nonfinite Woodbury Gram matrix");
        }
        lower_.assign(lambda.size(),std::vector<double>(lambda.size()));
        for(std::size_t i=0;i<lambda.size();++i){
            PetscCheck(gram[i][i]>=0.,comm,PETSC_ERR_ARG_WRONG,"Nonpositive prior inverse on sampled mode");
            for(std::size_t j=0;j<=i;++j){
                double a=gram[i][j],b=gram[j][i];
                const double s=std::max({1.,std::abs(a),std::abs(b)});
                PetscCheck(std::abs(a/s-b/s)<=symmetry_tolerance,comm,PETSC_ERR_ARG_WRONG,"Sampled inverse prior not symmetric");
                double z=.5*a+.5*b+(i==j?1.:0.);
                for(std::size_t t=0;t<j;++t)z-=lower_[i][t]*lower_[j][t];
                if(i==j){PetscCheck(z>0&&std::isfinite(z),comm,PETSC_ERR_ARG_WRONG,"Woodbury correction not SPD");lower_[i][i]=std::sqrt(z);}
                else {lower_[i][j]=z/lower_[j][j];PetscCheck(std::isfinite(lower_[i][j]),comm,PETSC_ERR_FP,"Nonfinite Woodbury factor");}
            }
        }
        inverse_=S;
        PetscCall(MatCreateShell(comm,np,np,n,n,this,&shell_));
        PetscCall(MatShellSetOperation(shell_,MATOP_MULT,(void(*)(void))apply));
        PetscCall(MatShellSetOperation(shell_,MATOP_MULT_TRANSPOSE,(void(*)(void))apply));
        PetscFunctionReturn(0);
    }
};
} // namespace eonopt
#endif
