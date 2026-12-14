#include "eonopt/hpc_backends.hpp"

namespace eonopt {
namespace {
void checked(PetscErrorCode error){if(error)throw std::runtime_error("PETSc error "+std::to_string(error));}
struct TaoOwner { Tao value=nullptr;~TaoOwner(){if(value)TaoDestroy(&value);} };
}
TaoResult optimize_tao(Vec x,Vec lower,Vec upper,TaoValueGradient callback,void* ctx,PetscInt budget,PetscInt iterations) {
    ensure(x&&lower&&upper&&callback&&budget>0&&iterations>0,"invalid TAO arguments");
    PetscBool initialized=PETSC_FALSE;checked(PetscInitialized(&initialized));ensure(initialized,"initialize PETSc before TAO");
    MPI_Comm comm=PetscObjectComm(reinterpret_cast<PetscObject>(x));
    TaoOwner tao;
    checked(TaoCreate(comm,&tao.value));
    checked(TaoSetType(tao.value,TAOBLMVM));
    checked(TaoSetSolution(tao.value,x));
    checked(TaoSetVariableBounds(tao.value,lower,upper));
    checked(TaoSetObjectiveAndGradient(tao.value,nullptr,callback,ctx));
    checked(TaoSetMaximumFunctionEvaluations(tao.value,budget));
    checked(TaoSetMaximumIterations(tao.value,iterations));
    checked(TaoSetTolerances(tao.value,1e-8,1e-8,1e-8));
    checked(TaoSolve(tao.value));
    TaoResult r{};
    PetscReal cnorm=0,step=0;
    checked(TaoGetSolutionStatus(tao.value,&r.iterations,&r.objective,&r.gradient_norm,&cnorm,&step,&r.reason));
    return r;
}
} // namespace eonopt
