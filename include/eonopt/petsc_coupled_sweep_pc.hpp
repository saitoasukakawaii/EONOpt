#pragma once
#ifdef EONOPT_HAS_PETSC
#include "eonopt/petsc_lower_block_pc.hpp"
namespace eonopt {
/** Bidirectional fixed physical-block correction on a frozen P.
 * L = lower block inverse in supplied order, U = lower block inverse in
 * reversed order. B = L + U (I - P L).
 * The transpose is L^T (I - P^T U^T) + U^T. This includes both directions
 * of interface feedback in P and can use fixed multigrid subblock inverses.
 * It is NOT an exact added-mass Schur complement. Assembled P retained;
 * caller owns P and must keep it frozen for the lifetime of this PC.
 */
class PetscCoupledSweepPC {
    Mat p_=nullptr;
    PC lower_=nullptr,upper_=nullptr;
    Vec first_=nullptr,residual_=nullptr,second_=nullptr;
    PetscLowerBlockPC l_,u_;
    bool ready_=false;
    static PetscErrorCode apply(PC pc,Vec x,Vec y,bool transpose){
        PetscFunctionBeginUser;void* raw=nullptr;PetscCall(PCShellGetContext(pc,&raw));
        auto& a=*static_cast<PetscCoupledSweepPC*>(raw);auto comm=PetscObjectComm((PetscObject)pc);
        PetscCheck(a.ready_&&x!=y,comm,PETSC_ERR_ARG_WRONGSTATE,"Unready or aliased coupled sweep");
        if(transpose){
            PetscCall(PCApplyTranspose(a.upper_,x,a.first_));
            PetscCall(MatMultTranspose(a.p_,a.first_,a.residual_));
            PetscCall(VecAYPX(a.residual_,-1.,x));
            PetscCall(PCApplyTranspose(a.lower_,a.residual_,a.second_));
        }else{
            PetscCall(PCApply(a.lower_,x,a.first_));
            PetscCall(MatMult(a.p_,a.first_,a.residual_));
            PetscCall(VecAYPX(a.residual_,-1.,x));
            PetscCall(PCApply(a.upper_,a.residual_,a.second_));
        }
        PetscCall(VecWAXPY(y,1.,a.first_,a.second_));PetscFunctionReturn(0);
    }
    static PetscErrorCode forward(PC p,Vec x,Vec y){return apply(p,x,y,false);}
    static PetscErrorCode transpose(PC p,Vec x,Vec y){return apply(p,x,y,true);}
public:
    PetscCoupledSweepPC()=default;
    PetscCoupledSweepPC(const PetscCoupledSweepPC&)=delete;PetscCoupledSweepPC& operator=(const PetscCoupledSweepPC&)=delete;
    ~PetscCoupledSweepPC(){if(lower_)PCDestroy(&lower_);if(upper_)PCDestroy(&upper_);if(first_)VecDestroy(&first_);if(residual_)VecDestroy(&residual_);if(second_)VecDestroy(&second_);}
    PetscErrorCode initialize(Mat p,const std::vector<std::vector<PetscInt>>& rows,
            const std::vector<int>& multigrid={},const std::vector<BlockSchurCorrection>& corrections={}){
        PetscFunctionBeginUser;
        PetscCheck(p&&!p_,PETSC_COMM_SELF,PETSC_ERR_ARG_WRONGSTATE,"Invalid coupled sweep matrix/setup");
        auto comm=PetscObjectComm((PetscObject)p);p_=p;
        PetscCall(l_.initialize(p,rows,MATSOLVERMUMPS,corrections,multigrid));
        std::vector<std::vector<PetscInt>> reversed;std::vector<int> rm;std::vector<BlockSchurCorrection> rc;
        int ok=1,all=0;
        try{reversed.assign(rows.rbegin(),rows.rend());int last=static_cast<int>(rows.size())-1;
            for(int i:multigrid)rm.push_back(last-i);
            for(auto c:corrections)rc.push_back({last-c.target,last-c.eliminate});
        }catch(...){ok=0;}
        PetscCallMPI(MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,comm));PetscCheck(all,comm,PETSC_ERR_MEM,"Coupled sweep reverse map allocation failed");
        PetscCall(u_.initialize(p,reversed,MATSOLVERMUMPS,rc,rm));
        PetscCall(PCCreate(comm,&lower_));PetscCall(PCSetOperators(lower_,p,p));PetscCall(l_.attach(lower_));PetscCall(PCSetUp(lower_));
        PetscCall(PCCreate(comm,&upper_));PetscCall(PCSetOperators(upper_,p,p));PetscCall(u_.attach(upper_));PetscCall(PCSetUp(upper_));
        PetscCall(MatCreateVecs(p,&first_,nullptr));PetscCall(VecDuplicate(first_,&residual_));PetscCall(VecDuplicate(first_,&second_));
        ready_=true;PetscFunctionReturn(0);
    }
    PetscErrorCode attach(PC pc){
        PetscFunctionBeginUser;PetscCheck(ready_&&pc,PETSC_COMM_SELF,PETSC_ERR_ARG_WRONGSTATE,"Initialize coupled sweep before attach");
        PetscCall(PCSetType(pc,PCSHELL));PetscCall(PCShellSetContext(pc,this));PetscCall(PCShellSetApply(pc,forward));PetscCall(PCShellSetApplyTranspose(pc,transpose));
        PetscCall(PCShellSetName(pc,"eonopt_bidirectional_physics_sweep"));PetscFunctionReturn(0);
    }
};
}
#endif
