#pragma once
#ifdef EONOPT_HAS_PETSC
#include <petscksp.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace eonopt {
namespace spatial_detail {
struct VecWork {
    Vec v=nullptr;
    VecWork()=default;VecWork(const VecWork&)=delete;VecWork& operator=(const VecWork&)=delete;
    ~VecWork(){if(v)VecDestroy(&v);}
};
struct MatWork {
    Mat v=nullptr;
    MatWork()=default;MatWork(const MatWork&)=delete;MatWork& operator=(const MatWork&)=delete;
    ~MatWork(){if(v)MatDestroy(&v);}
};
struct KspWork {
    KSP v=nullptr;
    KspWork()=default;KspWork(const KspWork&)=delete;KspWork& operator=(const KspWork&)=delete;
    ~KspWork(){if(v)KSPDestroy(&v);}
};
inline PetscErrorCode same_layout(Vec a,Vec b){
    PetscFunctionBeginUser;
    MPI_Comm comm=PetscObjectComm((PetscObject)a);
    PetscInt an,bn,al,ah,bl,bh;int cmp=MPI_UNEQUAL;
    PetscCall(VecGetSize(a,&an));PetscCall(VecGetSize(b,&bn));
    PetscCall(VecGetOwnershipRange(a,&al,&ah));PetscCall(VecGetOwnershipRange(b,&bl,&bh));
    PetscCallMPI(MPI_Comm_compare(comm,PetscObjectComm((PetscObject)b),&cmp));
    int ok=an==bn&&al==bl&&ah==bh&&(cmp==MPI_IDENT||cmp==MPI_CONGRUENT),all=0;
    PetscCallMPI(MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,comm));
    PetscCheck(all,comm,PETSC_ERR_ARG_INCOMP,"Incompatible distributed vector layouts");
    PetscFunctionReturn(0);
}
inline PetscErrorCode square_on(Mat a,Vec layout){
    PetscFunctionBeginUser;
    VecWork x,y;PetscCall(MatCreateVecs(a,&x.v,&y.v));
    PetscCall(same_layout(layout,x.v));PetscCall(same_layout(layout,y.v));
    PetscFunctionReturn(0);
}
}
// Each rank supplies ONLY its owned material rows in solver-local order.
// Entries refer to the global PETSc control indices, which may be remote.
// Rows must be nonnegative, unique and sum to one (convex interpolation).
// The caller is responsible for the stable mesh-cell ID to local-row binding;
// this routine never gathers a global mesh or parameter vector.
using SpatialBasisRow=std::vector<std::pair<PetscInt,PetscReal>>;
inline PetscErrorCode create_spatial_basis(Vec parameter,const std::vector<SpatialBasisRow>& rows,Mat* output){
    PetscFunctionBeginUser;
    PetscCheck(parameter&&output,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing spatial basis argument");
    MPI_Comm comm=PetscObjectComm((PetscObject)parameter);
    PetscInt n,np,lo,hi;PetscCall(VecGetSize(parameter,&n));PetscCall(VecGetLocalSize(parameter,&np));PetscCall(VecGetOwnershipRange(parameter,&lo,&hi));
    int valid=n>0&&*output==nullptr&&rows.size()<=static_cast<std::size_t>(std::numeric_limits<PetscInt>::max()),all=0;
    for(const auto& row:rows){
        if(row.empty()||row.size()>static_cast<std::size_t>(n)){valid=0;continue;}
        PetscReal total=0.;std::vector<PetscInt> ids;ids.reserve(row.size());
        for(const auto& entry:row){
            if(entry.first<0||entry.first>=n||!std::isfinite(entry.second)||entry.second<0.)valid=0;
            ids.push_back(entry.first);total+=entry.second;
        }
        std::sort(ids.begin(),ids.end());
        if(std::adjacent_find(ids.begin(),ids.end())!=ids.end()||!std::isfinite(total)||std::abs(total-1.)>1e-12)valid=0;
    }
    PetscCallMPI(MPI_Allreduce(&valid,&all,1,MPI_INT,MPI_MIN,comm));
    PetscCheck(all,comm,PETSC_ERR_ARG_WRONG,"Invalid convex spatial basis row, control index or output");
    const auto nr=static_cast<PetscInt>(rows.size());
    const unsigned long long local_count=static_cast<unsigned long long>(nr);
    unsigned long long global_count=0;
    PetscCallMPI(MPI_Allreduce(&local_count,&global_count,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,comm));
    PetscCheck(global_count>0&&global_count<=static_cast<unsigned long long>(std::numeric_limits<PetscInt>::max()),
        comm,PETSC_ERR_ARG_SIZ,"Empty or oversized global spatial basis");
    const auto global_rows=static_cast<PetscInt>(global_count);
    std::vector<PetscInt> dn(rows.size(),0),on(rows.size(),0);
    for(std::size_t j=0;j<rows.size();++j)for(const auto& e:rows[j]){if(e.first>=lo&&e.first<hi)++dn[j];else ++on[j];}
    spatial_detail::MatWork b;
    PetscCall(MatCreateAIJ(comm,nr,np,global_rows,n,0,dn.data(),0,on.data(),&b.v));
    PetscCall(MatSetOption(b.v,MAT_NEW_NONZERO_ALLOCATION_ERR,PETSC_TRUE));
    PetscInt start,end;PetscCall(MatGetOwnershipRange(b.v,&start,&end));
    PetscCheck(end-start==nr,comm,PETSC_ERR_PLIB,"Spatial basis row ownership mismatch");
    for(PetscInt j=0;j<nr;++j)for(const auto& e:rows[static_cast<std::size_t>(j)])
        PetscCall(MatSetValue(b.v,start+j,e.first,e.second,INSERT_VALUES));
    PetscCall(MatAssemblyBegin(b.v,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(b.v,MAT_FINAL_ASSEMBLY));
    *output=b.v;b.v=nullptr;PetscFunctionReturn(0);
}
// Prior Q=alpha*M+beta*K using assembled, real symmetric mass and stiffness
// matrices supplied by the caller. M must be positive definite, K PSD;
// nullspace, constraints, units and discretization belong to the caller.
// Returns an owned assembled sparse matrix; not a squared SPDE prior.
inline PetscErrorCode create_spatial_prior(Mat mass,Mat stiffness,PetscReal alpha,PetscReal beta,Mat* output){
    using namespace spatial_detail;
    PetscFunctionBeginUser;
    PetscCheck(mass&&output,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing prior mass or output");
    MPI_Comm comm=PetscObjectComm((PetscObject)mass);
    PetscCheck(!*output&&std::isfinite(alpha)&&alpha>0&&std::isfinite(beta)&&beta>=0&&(beta==0||stiffness),
        comm,PETSC_ERR_ARG_WRONG,"Invalid spatial prior weights or output");
    VecWork x,y;PetscCall(MatCreateVecs(mass,&x.v,&y.v));PetscCall(same_layout(x.v,y.v));
    if(beta>0)PetscCall(square_on(stiffness,x.v));
    MatWork q;PetscCall(MatDuplicate(mass,MAT_COPY_VALUES,&q.v));PetscCall(MatScale(q.v,alpha));
    if(beta>0)PetscCall(MatAXPY(q.v,beta,stiffness,DIFFERENT_NONZERO_PATTERN));
    PetscCall(MatSetOption(q.v,MAT_SYMMETRIC,PETSC_TRUE));
    *output=q.v;q.v=nullptr;PetscFunctionReturn(0);
}
// Distributed precision H=J^T W J+Q. J may be a rectangular MatShell.
// W and Q are optional; absent W is identity, absent Q is zero.
// Contract: fixed linear J, symmetric PSD W/Q, SPD total H. Borrowed
// operators must remain valid and unchanged; not reentrant/thread safe.
// No global parameter gather or dense normal matrix.
class PetscSpatialPrecision {
    Mat j_=nullptr,w_=nullptr,q_=nullptr,h_=nullptr;
    spatial_detail::VecWork observation_,weighted_,prior_;
    static PetscErrorCode multiply(Mat shell,Vec x,Vec y){
        PetscFunctionBeginUser;void* ctx=nullptr;PetscCall(MatShellGetContext(shell,&ctx));
        auto& c=*static_cast<PetscSpatialPrecision*>(ctx);
        PetscCall(MatMult(c.j_,x,c.observation_.v));
        Vec obs=c.observation_.v;
        if(c.w_){PetscCall(MatMult(c.w_,obs,c.weighted_.v));obs=c.weighted_.v;}
        PetscCall(MatMultTranspose(c.j_,obs,y));
        if(c.q_){PetscCall(MatMult(c.q_,x,c.prior_.v));PetscCall(VecAXPY(y,1.,c.prior_.v));}
        PetscFunctionReturn(0);
    }
public:
    PetscSpatialPrecision()=default;
    PetscSpatialPrecision(const PetscSpatialPrecision&)=delete;
    PetscSpatialPrecision& operator=(const PetscSpatialPrecision&)=delete;
    ~PetscSpatialPrecision(){if(h_)MatDestroy(&h_);}
    Mat get()const noexcept{return h_;}
    PetscErrorCode initialize(Mat J,Mat W=nullptr,Mat Q=nullptr){
        static_assert(std::is_same<PetscScalar,double>::value,"Spatial precision requires real double PETSc");
        using namespace spatial_detail;
        PetscFunctionBeginUser;
        PetscCheck(J,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing observation Jacobian");
        MPI_Comm comm=PetscObjectComm((PetscObject)J);
        PetscCheck(!h_&&!observation_.v,comm,PETSC_ERR_ARG_WRONGSTATE,"Precision already initialized");
        VecWork param;PetscCall(MatCreateVecs(J,&param.v,&observation_.v));
        PetscInt n,np,m;PetscCall(VecGetSize(param.v,&n));PetscCall(VecGetLocalSize(param.v,&np));PetscCall(VecGetSize(observation_.v,&m));
        PetscCheck(n>0&&m>0,comm,PETSC_ERR_ARG_SIZ,"Empty precision layout");
        if(W){PetscCall(square_on(W,observation_.v));PetscCall(VecDuplicate(observation_.v,&weighted_.v));}
        if(Q){PetscCall(square_on(Q,param.v));PetscCall(VecDuplicate(param.v,&prior_.v));}
        j_=J;w_=W;q_=Q;
        PetscCall(MatCreateShell(comm,np,np,n,n,this,&h_));
        PetscCall(MatShellSetOperation(h_,MATOP_MULT,(void(*)(void))multiply));
        PetscCall(MatShellSetOperation(h_,MATOP_MULT_TRANSPOSE,(void(*)(void))multiply));
        PetscFunctionReturn(0);
    }
};
struct PetscPrecisionOptions {PetscReal rtol=1e-10,atol=0.;PetscInt max_iterations=200;};
struct PetscPrecisionAudit {
    PetscInt iterations=0;
    KSPConvergedReason reason=KSP_CONVERGED_ITERATING;
    PetscReal residual=0.,rhs_norm=0.,tolerance=0.;
};
namespace spatial_detail {
inline PetscErrorCode apply_fixed_inverse(PC pc,Vec x,Vec y){
    PetscFunctionBeginUser;void* raw=nullptr;PetscCall(PCShellGetContext(pc,&raw));
    PetscCheck(raw,PetscObjectComm((PetscObject)pc),PETSC_ERR_ARG_WRONGSTATE,"Missing fixed inverse PC");
    PetscCall(MatMult(static_cast<Mat>(raw),x,y));PetscFunctionReturn(0);
}
}
// Dedicated zero-initial-guess CG. Optional P supplies a positive diagonal
// for Jacobi; alternatively inverse_pc is a fixed linear SPD inverse map.
// Otherwise PCNONE. No options-database override of CG or the
// convergence contract. Independently evaluate true residual after KSPSolve.
inline PetscErrorCode solve_spatial_precision(Mat H,Vec rhs,Vec x,const PetscPrecisionOptions& options={},
                                              PetscPrecisionAudit* audit=nullptr,Mat P=nullptr,Mat inverse_pc=nullptr){
    using namespace spatial_detail;
    PetscFunctionBeginUser;
    PetscCheck(H&&rhs&&x&&rhs!=x,PETSC_COMM_SELF,PETSC_ERR_ARG_WRONG,"Invalid precision solve arguments");
    MPI_Comm comm=PetscObjectComm((PetscObject)H);
    PetscCheck(std::isfinite(options.rtol)&&options.rtol>0&&options.rtol<1&&std::isfinite(options.atol)&&options.atol>=0&&options.max_iterations>0,
        comm,PETSC_ERR_ARG_WRONG,"Invalid precision tolerances");
    PetscCheck(!(P&&inverse_pc),comm,PETSC_ERR_ARG_WRONG,"Choose Jacobi matrix or fixed inverse PC, not both");
    PetscCall(same_layout(rhs,x));PetscCall(square_on(H,rhs));if(P)PetscCall(square_on(P,rhs));
    if(inverse_pc)PetscCall(square_on(inverse_pc,rhs));
    PetscPrecisionAudit a;PetscCall(VecNorm(rhs,NORM_2,&a.rhs_norm));
    PetscCheck(std::isfinite(a.rhs_norm),comm,PETSC_ERR_FP,"Nonfinite precision RHS");
    a.tolerance=std::max(options.atol,options.rtol*a.rhs_norm);
    KspWork k;PetscCall(KSPCreate(comm,&k.v));PetscCall(KSPSetType(k.v,KSPCG));
    PetscCall(KSPSetOperators(k.v,H,P?P:H));PC pc;PetscCall(KSPGetPC(k.v,&pc));
    if(P){
        VecWork diag;PetscCall(VecDuplicate(rhs,&diag.v));PetscCall(MatGetDiagonal(P,diag.v));
        PetscReal min,max;PetscCall(VecMin(diag.v,nullptr,&min));PetscCall(VecNorm(diag.v,NORM_INFINITY,&max));
        PetscCheck(min>0&&std::isfinite(max),comm,PETSC_ERR_ARG_WRONG,"Nonpositive or nonfinite precision preconditioner diagonal");
    }
    if(inverse_pc){
        PetscCall(PCSetType(pc,PCSHELL));PetscCall(PCShellSetContext(pc,inverse_pc));
        PetscCall(PCShellSetApply(pc,apply_fixed_inverse));
    }else PetscCall(PCSetType(pc,P?PCJACOBI:PCNONE));
    PetscCall(KSPSetNormType(k.v,KSP_NORM_UNPRECONDITIONED));
    PetscCall(KSPSetTolerances(k.v,options.rtol,options.atol,PETSC_DEFAULT,options.max_iterations));
    PetscCall(KSPSetInitialGuessNonzero(k.v,PETSC_FALSE));PetscCall(VecSet(x,0.));
    PetscCall(KSPSolve(k.v,rhs,x));PetscCall(KSPGetConvergedReason(k.v,&a.reason));PetscCall(KSPGetIterationNumber(k.v,&a.iterations));
    VecWork residual;PetscCall(VecDuplicate(rhs,&residual.v));PetscCall(MatMult(H,x,residual.v));PetscCall(VecAXPY(residual.v,-1.,rhs));PetscCall(VecNorm(residual.v,NORM_2,&a.residual));
    if(audit)*audit=a;
    PetscCheck(a.reason>0&&std::isfinite(a.residual)&&a.residual<=a.tolerance,
        comm,PETSC_ERR_NOT_CONVERGED,"Precision solve failed true-residual gate: residual %g tolerance %g",(double)a.residual,(double)a.tolerance);
    PetscFunctionReturn(0);
}
inline PetscErrorCode spatial_functional_variance(Mat H,Vec gradient,Vec work,PetscReal* variance,
    const PetscPrecisionOptions& options={},PetscPrecisionAudit* audit=nullptr,Mat P=nullptr,Mat inverse_pc=nullptr){
    PetscFunctionBeginUser;
    PetscCheck(variance,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing functional variance output");
    PetscCall(solve_spatial_precision(H,gradient,work,options,audit,P,inverse_pc));
    PetscScalar v;PetscCall(VecDot(gradient,work,&v));
    PetscReal real=PetscRealPart(v);
    PetscCheck(std::isfinite(real)&&real>=0,PetscObjectComm((PetscObject)H),PETSC_ERR_FP,"Invalid functional variance");
    *variance=real;PetscFunctionReturn(0);
}
} // namespace eonopt
#endif
