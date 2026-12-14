#pragma once
#ifdef EONOPT_HAS_PETSC
#include "eonopt/petsc_spatial_precision.hpp"

namespace eonopt {
// Inverse of mu I + U diag(lambda) U^T for orthonormal distributed
// Ritz columns and nonnegative eigenvalues. This is a shifted Euclidean
// low-rank PC, not a generalized prior-whitened Woodbury inverse.
// Owner borrows immutable modes, which must outlive it. Real double only.
class PetscShiftedRitzInverse {
    Mat shell_=nullptr;
    PetscReal shift_=0.;
    std::vector<Vec> modes_;
    std::vector<PetscReal> inverse_;
    static PetscErrorCode multiply(Mat shell,Vec x,Vec y){
        PetscFunctionBeginUser;
        void* raw=nullptr;PetscCall(MatShellGetContext(shell,&raw));
        const auto& c=*static_cast<PetscShiftedRitzInverse*>(raw);
        PetscCheck(x!=y,PetscObjectComm((PetscObject)shell),PETSC_ERR_ARG_WRONG,"Aliased Ritz inverse vectors");
        // Split into the orthogonal complement and the retained modes.
        // Avoid subtracting nearly equal inverse eigenvalues for large lambda.
        PetscCall(VecCopy(x,y));
        std::vector<PetscScalar> coeff(c.modes_.size());
        if(!coeff.empty())PetscCall(VecMDot(x,static_cast<PetscInt>(coeff.size()),c.modes_.data(),coeff.data()));
        for(std::size_t j=0;j<coeff.size();++j)PetscCall(VecAXPY(y,-coeff[j],c.modes_[j]));
        PetscCall(VecScale(y,1./c.shift_));
        for(std::size_t j=0;j<coeff.size();++j)PetscCall(VecAXPY(y,coeff[j]*c.inverse_[j],c.modes_[j]));
        PetscReal norm;PetscCall(VecNorm(y,NORM_INFINITY,&norm));
        PetscCheck(std::isfinite(norm),PetscObjectComm((PetscObject)shell),PETSC_ERR_FP,"Nonfinite Ritz inverse");
        PetscFunctionReturn(0);
    }
public:
    PetscShiftedRitzInverse()=default;
    PetscShiftedRitzInverse(const PetscShiftedRitzInverse&)=delete;
    PetscShiftedRitzInverse& operator=(const PetscShiftedRitzInverse&)=delete;
    ~PetscShiftedRitzInverse(){if(shell_)MatDestroy(&shell_);}
    Mat get()const noexcept{return shell_;}
    PetscErrorCode initialize(Vec layout,PetscReal shift,const std::vector<Vec>& modes,
                              const std::vector<PetscReal>& eigenvalues,PetscReal orth_tolerance=1e-10){
        static_assert(std::is_same<PetscScalar,double>::value,"Ritz inverse requires real double PETSc");
        PetscFunctionBeginUser;
        PetscCheck(layout,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing Ritz layout");
        MPI_Comm comm=PetscObjectComm((PetscObject)layout);
        PetscInt n,np;PetscCall(VecGetSize(layout,&n));PetscCall(VecGetLocalSize(layout,&np));
        int valid=!shell_&&n>0&&std::isfinite(shift)&&shift>0&&std::isfinite(1./shift)&&
            std::isfinite(orth_tolerance)&&orth_tolerance>0&&orth_tolerance<1&&modes.size()==eigenvalues.size()&&
            modes.size()<=256&&modes.size()<=static_cast<std::size_t>(n),all=0;
        for(auto v:modes)if(!v)valid=0;
        for(auto l:eigenvalues)if(!std::isfinite(l)||l<0||!std::isfinite(shift+l)||!(1./(shift+l)>0))valid=0;
        PetscCallMPI(MPI_Allreduce(&valid,&all,1,MPI_INT,MPI_MIN,comm));
        PetscCheck(all,comm,PETSC_ERR_ARG_WRONG,"Invalid Ritz inverse setup");
        PetscInt k=static_cast<PetscInt>(modes.size()),mn,mx;
        PetscCallMPI(MPI_Allreduce(&k,&mn,1,MPIU_INT,MPI_MIN,comm));PetscCallMPI(MPI_Allreduce(&k,&mx,1,MPIU_INT,MPI_MAX,comm));
        PetscCheck(mn==mx,comm,PETSC_ERR_ARG_WRONG,"Rank-inconsistent Ritz count");
        auto consistent=[&](PetscReal v)->PetscErrorCode{
            PetscReal a,b;PetscCallMPI(MPI_Allreduce(&v,&a,1,MPIU_REAL,MPI_MIN,comm));PetscCallMPI(MPI_Allreduce(&v,&b,1,MPIU_REAL,MPI_MAX,comm));
            PetscCheck(a==b,comm,PETSC_ERR_ARG_WRONG,"Rank-inconsistent Ritz metadata");return 0;
        };
        PetscCall(consistent(shift));PetscCall(consistent(orth_tolerance));
        for(auto v:eigenvalues)PetscCall(consistent(v));
        for(auto v:modes)PetscCall(spatial_detail::same_layout(layout,v));
        for(std::size_t i=0;i<modes.size();++i)for(std::size_t j=0;j<=i;++j){
            PetscScalar d;PetscCall(VecDot(modes[i],modes[j],&d));
            PetscCheck(std::isfinite(d)&&std::abs(d-(i==j?1.:0.))<=orth_tolerance,comm,PETSC_ERR_ARG_WRONG,"Ritz modes are not orthonormal");
        }
        modes_=modes;shift_=shift;inverse_.clear();
        for(auto v:eigenvalues)inverse_.push_back(1./(shift+v));
        PetscCall(MatCreateShell(comm,np,np,n,n,this,&shell_));
        PetscCall(MatShellSetOperation(shell_,MATOP_MULT,(void(*)(void))multiply));
        PetscCall(MatShellSetOperation(shell_,MATOP_MULT_TRANSPOSE,(void(*)(void))multiply));
        PetscFunctionReturn(0);
    }
};
} // namespace eonopt
#endif
