#pragma once
#ifdef EONOPT_HAS_PETSC
#include <petscksp.h>
#include <algorithm>
#include <memory>
#include <vector>
#include <limits>
#include <type_traits>

namespace eonopt {
/** Fixed lower-triangular block preconditioner of an assembled reference P.
 * Blocks are a disjoint complete partition of the owned global rows, in
 * the caller's order. Only the diagonal and lower submatrices are extracted.
 * Diagonal blocks use fixed direct factors; the transpose is the exact
 * transpose of this approximate inverse, not another forward sweep.
 * Collective initialization/apply, real double PETSc, not thread-safe.
 * The owning object must outlive the attached PCSHELL/KSP.
 */
class PetscLowerBlockPC {
    struct Block {
        IS rows=nullptr,to=nullptr;
        Vec solution=nullptr,rhs=nullptr,work=nullptr;
        VecScatter scatter=nullptr;
        KSP ksp=nullptr;
        ~Block(){
            if(ksp)KSPDestroy(&ksp);
            if(scatter)VecScatterDestroy(&scatter);
            if(work)VecDestroy(&work);if(rhs)VecDestroy(&rhs);if(solution)VecDestroy(&solution);
            if(to)ISDestroy(&to);if(rows)ISDestroy(&rows);
        }
    };
    MPI_Comm comm_=MPI_COMM_NULL;
    Vec layout_=nullptr;
    std::vector<std::unique_ptr<Block>> blocks_;
    std::vector<Mat> lower_;
    bool ready_=false;
    Mat at(std::size_t i,std::size_t j)const{return lower_.at(i*blocks_.size()+j);}
    static PetscErrorCode apply(PC pc,Vec x,Vec y,bool transpose){
        PetscFunctionBeginUser;void* raw=nullptr;PetscCall(PCShellGetContext(pc,&raw));
        auto& a=*static_cast<PetscLowerBlockPC*>(raw);
        PetscCheck(a.ready_&&x!=y,a.comm_,PETSC_ERR_ARG_WRONGSTATE,"Unready or aliased block PC");
        auto n=a.blocks_.size();PetscCall(VecSet(y,0));
        for(std::size_t k=0;k<n;++k){
            const auto i=transpose?n-1-k:k;auto& b=*a.blocks_[i];
            PetscCall(VecScatterBegin(b.scatter,x,b.rhs,INSERT_VALUES,SCATTER_FORWARD));
            PetscCall(VecScatterEnd(b.scatter,x,b.rhs,INSERT_VALUES,SCATTER_FORWARD));
            if(transpose){
                for(std::size_t j=i+1;j<n;++j){PetscCall(MatMultTranspose(a.at(j,i),a.blocks_[j]->solution,b.work));PetscCall(VecAXPY(b.rhs,-1,b.work));}
                PetscCall(KSPSolveTranspose(b.ksp,b.rhs,b.solution));
            }else{
                for(std::size_t j=0;j<i;++j){PetscCall(MatMult(a.at(i,j),a.blocks_[j]->solution,b.work));PetscCall(VecAXPY(b.rhs,-1,b.work));}
                PetscCall(KSPSolve(b.ksp,b.rhs,b.solution));
            }
            KSPConvergedReason reason;PetscCall(KSPGetConvergedReason(b.ksp,&reason));
            PetscCheck(reason>0,a.comm_,PETSC_ERR_NOT_CONVERGED,"Block diagonal factor solve failed");
            PetscCall(VecScatterBegin(b.scatter,b.solution,y,INSERT_VALUES,SCATTER_REVERSE));
            PetscCall(VecScatterEnd(b.scatter,b.solution,y,INSERT_VALUES,SCATTER_REVERSE));
        }
        PetscFunctionReturn(0);
    }
    static PetscErrorCode forward(PC p,Vec x,Vec y){return apply(p,x,y,false);}
    static PetscErrorCode transpose(PC p,Vec x,Vec y){return apply(p,x,y,true);}
public:
    PetscLowerBlockPC()=default;
    PetscLowerBlockPC(const PetscLowerBlockPC&)=delete;
    PetscLowerBlockPC& operator=(const PetscLowerBlockPC&)=delete;
    ~PetscLowerBlockPC(){
        blocks_.clear();for(auto& m:lower_)if(m)MatDestroy(&m);if(layout_)VecDestroy(&layout_);
    }
    PetscErrorCode initialize(Mat p,const std::vector<std::vector<PetscInt>>& owned_rows,
                              MatSolverType factor=MATSOLVERMUMPS){
        static_assert(std::is_same<PetscScalar,double>::value,"block PC requires real double PETSc");
        PetscFunctionBeginUser;
        PetscCheck(p,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing block preconditioner matrix");
        comm_=PetscObjectComm((PetscObject)p);
        PetscCheck(!layout_&&!ready_,comm_,PETSC_ERR_ARG_WRONGSTATE,"Block PC already initialized");
        int count=owned_rows.size()<=32?static_cast<int>(owned_rows.size()):0,min=0,max=0;
        PetscCallMPI(MPI_Allreduce(&count,&min,1,MPI_INT,MPI_MIN,comm_));
        PetscCallMPI(MPI_Allreduce(&count,&max,1,MPI_INT,MPI_MAX,comm_));
        PetscCheck(min==max&&min>0,comm_,PETSC_ERR_ARG_WRONG,"Block count must agree (1..32)");
        PetscInt R,C,nr,nc,lo,hi;
        PetscCall(MatGetSize(p,&R,&C));PetscCall(MatGetLocalSize(p,&nr,&nc));PetscCall(MatGetOwnershipRange(p,&lo,&hi));
        int valid=R==C&&nr==nc&&nr==hi-lo,global=0;
        std::vector<PetscInt> all;
        try{
            all.reserve(static_cast<std::size_t>(nr));
            for(const auto& ids:owned_rows){
                if(ids.size()>static_cast<std::size_t>(nr))valid=0;
                all.insert(all.end(),ids.begin(),ids.end());
            }
            std::sort(all.begin(),all.end());
            if(all.size()!=static_cast<std::size_t>(nr))valid=0;
            if(valid)for(PetscInt i=0;i<nr;++i)if(all[i]!=lo+i)valid=0;
            blocks_.reserve(count);lower_.assign(static_cast<std::size_t>(count)*count,nullptr);
            for(int i=0;i<count;++i)blocks_.push_back(std::make_unique<Block>());
        }catch(...){valid=0;}
        PetscCallMPI(MPI_Allreduce(&valid,&global,1,MPI_INT,MPI_MIN,comm_));
        PetscCheck(global,comm_,PETSC_ERR_ARG_WRONG,"Owned block rows must partition the square P without duplicates");
        PetscCall(MatCreateVecs(p,&layout_,nullptr));
        for(int i=0;i<count;++i){
            auto& b=*blocks_[i];PetscInt local=static_cast<PetscInt>(owned_rows[i].size()),size=0;
            PetscCallMPI(MPI_Allreduce(&local,&size,1,MPIU_INT,MPI_SUM,comm_));
            PetscCheck(size>0,comm_,PETSC_ERR_ARG_WRONG,"Globally empty block");
            PetscCall(ISCreateGeneral(comm_,local,owned_rows[i].data(),PETSC_COPY_VALUES,&b.rows));
        }
        for(int i=0;i<count;++i)for(int j=0;j<=i;++j)
            PetscCall(MatCreateSubMatrix(p,blocks_[i]->rows,blocks_[j]->rows,MAT_INITIAL_MATRIX,&lower_[static_cast<std::size_t>(i)*count+j]));
        for(int i=0;i<count;++i){
            auto& b=*blocks_[i];auto d=at(i,i);PetscInt begin,end;
            PetscCall(MatCreateVecs(d,&b.solution,&b.rhs));PetscCall(VecDuplicate(b.rhs,&b.work));
            PetscCall(VecGetOwnershipRange(b.solution,&begin,&end));
            PetscCheck(end-begin==static_cast<PetscInt>(owned_rows[i].size()),comm_,PETSC_ERR_ARG_SIZ,"Subblock vector layout changed");
            PetscCall(ISCreateStride(comm_,end-begin,begin,1,&b.to));PetscCall(VecScatterCreate(layout_,b.rows,b.solution,b.to,&b.scatter));
            PetscCall(KSPCreate(comm_,&b.ksp));PetscCall(KSPSetOperators(b.ksp,d,d));PetscCall(KSPSetType(b.ksp,KSPPREONLY));
            PC pc=nullptr;PetscCall(KSPGetPC(b.ksp,&pc));PetscCall(PCSetType(pc,PCLU));PetscCall(PCFactorSetMatSolverType(pc,factor));
            PetscCall(KSPSetErrorIfNotConverged(b.ksp,PETSC_TRUE));PetscCall(KSPSetUp(b.ksp));
        }
        ready_=true;PetscFunctionReturn(0);
    }
    PetscErrorCode attach(PC pc){
        PetscFunctionBeginUser;
        PetscCheck(ready_&&pc,PETSC_COMM_SELF,PETSC_ERR_ARG_WRONGSTATE,"Initialize block PC before attach");
        PetscCall(PCSetType(pc,PCSHELL));PetscCall(PCShellSetContext(pc,this));
        PetscCall(PCShellSetApply(pc,forward));PetscCall(PCShellSetApplyTranspose(pc,transpose));
        PetscCall(PCShellSetName(pc,"eonopt_fixed_lower_block_inverse"));PetscFunctionReturn(0);
    }
};
}
#endif
