#pragma once
#ifdef EONOPT_HAS_PETSC
#include <petscksp.h>
#include <memory>
#include <vector>
#include <cmath>

namespace eonopt {
/** Fixed symmetric-order Galerkin V-cycle, with explicit transpose. GAMG
 * constructs interpolation only; use our own linear pre/post Jacobi and
 * coarse direct solve so no tolerance-dependent smoother enters the PC.
 * For real, possibly nonsymmetric A, replacing A and coarse solve by their
 * transposes in this symmetric-order cycle gives the exact transpose of
 * the linear preconditioner. Coarsest factor remains a reference direct
 * solve. Intended for elliptic subblocks; no pressure saddle-point claim.
 */
class PetscFixedGalerkin {
    struct Level {
        Mat a=nullptr,z=nullptr;
        Vec inv=nullptr,rhs=nullptr,solution=nullptr,residual=nullptr,work=nullptr;
        ~Level(){
            if(work)VecDestroy(&work);if(residual)VecDestroy(&residual);if(solution)VecDestroy(&solution);if(rhs)VecDestroy(&rhs);
            if(inv)VecDestroy(&inv);if(z)MatDestroy(&z);if(a)MatDestroy(&a);
        }
    };
    struct PCWork {PC p=nullptr;~PCWork(){if(p)PCDestroy(&p);}};
    MPI_Comm comm_=MPI_COMM_NULL;
    std::vector<std::unique_ptr<Level>> levels_;
    KSP coarse_=nullptr;
    PetscInt sweeps_=2;
    PetscReal omega_=.65;
    bool ready_=false;
    PetscErrorCode cycle(std::size_t i,bool transpose){
        PetscFunctionBeginUser;
        auto& l=*levels_[i];
        PetscCall(VecSet(l.solution,0.));
        if(i+1==levels_.size()){
            if(transpose)PetscCall(KSPSolveTranspose(coarse_,l.rhs,l.solution));else PetscCall(KSPSolve(coarse_,l.rhs,l.solution));
            KSPConvergedReason reason;PetscCall(KSPGetConvergedReason(coarse_,&reason));
            PetscCheck(reason>0,comm_,PETSC_ERR_NOT_CONVERGED,"Galerkin coarse solve failed");
            PetscFunctionReturn(0);
        }
        auto residual=[&]()->PetscErrorCode{
            PetscFunctionBeginUser;
            if(transpose)PetscCall(MatMultTranspose(l.a,l.solution,l.residual));else PetscCall(MatMult(l.a,l.solution,l.residual));
            PetscCall(VecAYPX(l.residual,-1.,l.rhs));PetscFunctionReturn(0);
        };
        auto smooth=[&]()->PetscErrorCode{
            PetscFunctionBeginUser;
            for(PetscInt k=0;k<sweeps_;++k){PetscCall(residual());PetscCall(VecPointwiseMult(l.work,l.inv,l.residual));PetscCall(VecAXPY(l.solution,omega_,l.work));}
            PetscFunctionReturn(0);
        };
        PetscCall(smooth());PetscCall(residual());
        auto& c=*levels_[i+1];
        PetscCall(MatMultTranspose(l.z,l.residual,c.rhs));PetscCall(cycle(i+1,transpose));
        PetscCall(MatMult(l.z,c.solution,l.work));PetscCall(VecAXPY(l.solution,1.,l.work));
        PetscCall(smooth());PetscFunctionReturn(0);
    }
    static PetscErrorCode apply(PC p,Vec x,Vec y,bool transpose){
        PetscFunctionBeginUser;void* ctx=nullptr;PetscCall(PCShellGetContext(p,&ctx));
        auto& self=*static_cast<PetscFixedGalerkin*>(ctx);
        PetscCheck(self.ready_&&x!=y,self.comm_,PETSC_ERR_ARG_WRONGSTATE,"Unready or aliased fixed cycle");
        PetscCall(VecCopy(x,self.levels_[0]->rhs));PetscCall(self.cycle(0,transpose));PetscCall(VecCopy(self.levels_[0]->solution,y));PetscFunctionReturn(0);
    }
    static PetscErrorCode forward(PC p,Vec x,Vec y){return apply(p,x,y,false);}
    static PetscErrorCode transpose(PC p,Vec x,Vec y){return apply(p,x,y,true);}
public:
    PetscFixedGalerkin()=default;
    PetscFixedGalerkin(const PetscFixedGalerkin&)=delete;
    PetscFixedGalerkin& operator=(const PetscFixedGalerkin&)=delete;
    ~PetscFixedGalerkin(){if(coarse_)KSPDestroy(&coarse_);}
    std::size_t levels()const{return levels_.size();}
    PetscErrorCode initialize(Mat a,PetscInt coarse_limit=24,PetscInt sweeps=2,PetscReal omega=.65){
        PetscFunctionBeginUser;
        PetscCheck(a,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing Galerkin fine matrix");
        comm_=PetscObjectComm((PetscObject)a);
        PetscCheck(levels_.empty()&&coarse_limit>0&&sweeps>0&&sweeps<=10&&omega>0&&omega<2,comm_,PETSC_ERR_ARG_WRONG,"Invalid fixed Galerkin setup");
        sweeps_=sweeps;omega_=omega;
        PCWork gamg;PetscCall(PCCreate(comm_,&gamg.p));PetscCall(PCSetOperators(gamg.p,a,a));PetscCall(PCSetType(gamg.p,PCGAMG));
        PetscCall(PCGAMGSetType(gamg.p,PCGAMGAGG));PetscCall(PCGAMGSetCoarseEqLim(gamg.p,coarse_limit));
        PetscCall(PCSetUp(gamg.p));PetscInt count=0;PetscCall(PCMGGetLevels(gamg.p,&count));
        PetscCheck(count>=2,comm_,PETSC_ERR_SUP,"GAMG did not provide a strictly coarser hierarchy");
        int allocated=1,all=0;
        try{levels_.reserve(count);for(PetscInt i=0;i<count;++i)levels_.push_back(std::make_unique<Level>());}catch(...){allocated=0;}
        PetscCallMPI(MPI_Allreduce(&allocated,&all,1,MPI_INT,MPI_MIN,comm_));
        PetscCheck(all,comm_,PETSC_ERR_MEM,"Galerkin level allocation failed");
        PetscCall(PetscObjectReference((PetscObject)a));levels_[0]->a=a;
        for(PetscInt i=0;i<count;++i){
            auto& l=*levels_[i];PetscCall(MatCreateVecs(l.a,&l.solution,&l.rhs));
            if(i+1<count){
                Mat z=nullptr;PetscCall(PCMGGetInterpolation(gamg.p,count-1-i,&z));
                PetscInt n,m;PetscCall(MatGetSize(z,&n,&m));PetscInt nr,nc;PetscCall(MatGetSize(l.a,&nr,&nc));
                PetscCheck(n==nr&&nr==nc&&m>0&&m<n,comm_,PETSC_ERR_ARG_SIZ,"Invalid coarsening interpolation");
                PetscCall(PetscObjectReference((PetscObject)z));l.z=z;
                PetscCall(MatPtAP(l.a,l.z,MAT_INITIAL_MATRIX,PETSC_DEFAULT,&levels_[i+1]->a));
                PetscCall(VecDuplicate(l.rhs,&l.residual));PetscCall(VecDuplicate(l.rhs,&l.work));PetscCall(VecDuplicate(l.rhs,&l.inv));
                PetscCall(MatGetDiagonal(l.a,l.inv));PetscCall(VecCopy(l.inv,l.work));PetscCall(VecAbs(l.work));PetscReal lo,hi;
                PetscCall(VecMin(l.work,nullptr,&lo));PetscCall(VecMax(l.work,nullptr,&hi));
                PetscCheck(!PetscIsInfOrNanReal(lo)&&!PetscIsInfOrNanReal(hi)&&hi>0&&lo>1e-14*hi,comm_,PETSC_ERR_ARG_WRONG,"Unsafe Galerkin Jacobi diagonal");
                PetscCall(VecReciprocal(l.inv));
            }
        }
        PetscCall(PCDestroy(&gamg.p));
        auto coarse=levels_.back()->a;PetscCall(KSPCreate(comm_,&coarse_));PetscCall(KSPSetOperators(coarse_,coarse,coarse));
        PetscCall(KSPSetType(coarse_,KSPPREONLY));PC pc=nullptr;PetscCall(KSPGetPC(coarse_,&pc));PetscCall(PCSetType(pc,PCLU));PetscCall(PCFactorSetMatSolverType(pc,MATSOLVERMUMPS));
        PetscCall(KSPSetErrorIfNotConverged(coarse_,PETSC_TRUE));PetscCall(KSPSetUp(coarse_));
        ready_=true;PetscFunctionReturn(0);
    }
    PetscErrorCode attach(PC p){
        PetscFunctionBeginUser;PetscCheck(ready_&&p,PETSC_COMM_SELF,PETSC_ERR_ARG_WRONGSTATE,"Initialize fixed Galerkin before attach");
        PetscCall(PCSetType(p,PCSHELL));PetscCall(PCShellSetContext(p,this));PetscCall(PCShellSetApply(p,forward));PetscCall(PCShellSetApplyTranspose(p,transpose));
        PetscCall(PCShellSetName(p,"eonopt_fixed_galerkin_vcycle"));PetscFunctionReturn(0);
    }
};
}
#endif
