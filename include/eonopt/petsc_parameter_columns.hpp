#pragma once
#ifdef EONOPT_HAS_PETSC
#include <petscmat.h>
#include <vector>
#include <limits>
#include <type_traits>

namespace eonopt {
// Collective rectangular matrix shell for a small set of distributed parameter
// columns. The state vectors stay distributed; only the small parameter vector
// is replicated. Transpose uses a batched VecMDot reduction. Real PETSc only.
// Borrowed columns must remain alive and unchanged until this object is destroyed.
// The shell must not outlive this owner. Not reentrant or thread-safe.
class PetscParameterColumns {
    Mat shell_=nullptr;
    Vec all_=nullptr;
    VecScatter scatter_=nullptr;
    std::vector<Vec> columns_;
    std::vector<PetscScalar> values_;
    PetscInt begin_=0,end_=0;
    static PetscErrorCode multiply(Mat matrix,Vec x,Vec y){
        PetscFunctionBeginUser;
        void* raw=nullptr;PetscCall(MatShellGetContext(matrix,&raw));
        auto& c=*static_cast<PetscParameterColumns*>(raw);
        PetscCall(VecScatterBegin(c.scatter_,x,c.all_,INSERT_VALUES,SCATTER_FORWARD));
        PetscCall(VecScatterEnd(c.scatter_,x,c.all_,INSERT_VALUES,SCATTER_FORWARD));
        const PetscScalar* v=nullptr;PetscCall(VecGetArrayRead(c.all_,&v));
        for(std::size_t i=0;i<c.values_.size();++i)c.values_[i]=v[i];
        PetscCall(VecRestoreArrayRead(c.all_,&v));
        PetscCall(VecSet(y,0));PetscCall(VecMAXPY(y,static_cast<PetscInt>(c.columns_.size()),c.values_.data(),c.columns_.data()));
        PetscFunctionReturn(0);
    }
    static PetscErrorCode transpose(Mat matrix,Vec x,Vec y){
        PetscFunctionBeginUser;
        void* raw=nullptr;PetscCall(MatShellGetContext(matrix,&raw));
        auto& c=*static_cast<PetscParameterColumns*>(raw);
        PetscCall(VecMDot(x,static_cast<PetscInt>(c.columns_.size()),c.columns_.data(),c.values_.data()));
        PetscScalar* v=nullptr;PetscCall(VecGetArray(y,&v));
        for(PetscInt i=c.begin_;i<c.end_;++i)v[i-c.begin_]=c.values_[static_cast<std::size_t>(i)];
        PetscCall(VecRestoreArray(y,&v));PetscFunctionReturn(0);
    }
public:
    PetscParameterColumns()=default;
    PetscParameterColumns(const PetscParameterColumns&)=delete;
    PetscParameterColumns& operator=(const PetscParameterColumns&)=delete;
    ~PetscParameterColumns(){if(shell_)MatDestroy(&shell_);if(scatter_)VecScatterDestroy(&scatter_);if(all_)VecDestroy(&all_);}
    Mat get()const noexcept{return shell_;}
    PetscErrorCode initialize(Vec parameter,const std::vector<Vec>& columns){
        static_assert(std::is_same<PetscScalar,double>::value,"parameter column shell requires real double PETSc");
        PetscFunctionBeginUser;
        PetscCheck(parameter,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing parameter layout");
        MPI_Comm comm=PetscObjectComm((PetscObject)parameter);
        PetscCheck(!shell_&&!scatter_&&!all_,comm,PETSC_ERR_ARG_WRONGSTATE,"Parameter columns already initialized");
        PetscInt d=0,np=0;PetscCall(VecGetSize(parameter,&d));PetscCall(VecGetLocalSize(parameter,&np));
        // Column count and validity must agree before any collective setup.
        int valid=d>0&&d<=1024&&columns.size()==static_cast<std::size_t>(d),all_valid=0;
        for(auto v:columns)if(!v)valid=0;
        PetscCallMPI(MPI_Allreduce(&valid,&all_valid,1,MPI_INT,MPI_MIN,comm));
        PetscCheck(all_valid,comm,PETSC_ERR_ARG_WRONG,"Expected one valid distributed column per parameter (max 1024)");
        PetscInt n=0,ns=0,lo=0,hi=0;
        PetscCall(VecGetSize(columns[0],&n));PetscCall(VecGetLocalSize(columns[0],&ns));PetscCall(VecGetOwnershipRange(columns[0],&lo,&hi));
        valid=n>0;
        for(Vec v:columns){PetscInt vn=0,vl=0,vh=0;int compare=MPI_UNEQUAL;
            PetscCall(VecGetSize(v,&vn));PetscCall(VecGetOwnershipRange(v,&vl,&vh));PetscCallMPI(MPI_Comm_compare(comm,PetscObjectComm((PetscObject)v),&compare));
            if(vn!=n||vl!=lo||vh!=hi||(compare!=MPI_IDENT&&compare!=MPI_CONGRUENT))valid=0;}
        PetscCallMPI(MPI_Allreduce(&valid,&all_valid,1,MPI_INT,MPI_MIN,comm));
        PetscCheck(all_valid,comm,PETSC_ERR_ARG_WRONG,"Inconsistent state column layout");
        try{columns_=columns;values_.resize(columns.size());}catch(...){valid=0;}
        PetscCallMPI(MPI_Allreduce(&valid,&all_valid,1,MPI_INT,MPI_MIN,comm));PetscCheck(all_valid,comm,PETSC_ERR_MEM,"Column workspace allocation failed");
        PetscCall(VecGetOwnershipRange(parameter,&begin_,&end_));
        PetscCall(VecScatterCreateToAll(parameter,&scatter_,&all_));
        PetscCall(MatCreateShell(comm,ns,np,n,d,this,&shell_));
        PetscCall(MatShellSetOperation(shell_,MATOP_MULT,(void(*)(void))multiply));
        PetscCall(MatShellSetOperation(shell_,MATOP_MULT_TRANSPOSE,(void(*)(void))transpose));
        PetscFunctionReturn(0);
    }
};
}
#endif
