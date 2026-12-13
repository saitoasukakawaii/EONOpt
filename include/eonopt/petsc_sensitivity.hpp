#pragma once
#ifdef EONOPT_HAS_PETSC
#include <petscksp.h>

namespace eonopt {
// Collective matrix-free reduced derivatives. The caller configures KSP for
// R_u and provides an R_p operator with both actions, e.g. PETSc MatShell.
// No replicated global vector or dense Jacobian is required. Work vectors
// must be distinct and have the layouts of the corresponding RHS/solution.
inline PetscErrorCode petsc_tangent_direction(KSP ksp,Mat rp,Vec dp,Vec rhs,Vec du) {
    PetscFunctionBeginUser;
    PetscCheck(rhs!=du&&dp!=rhs&&dp!=du,PetscObjectComm((PetscObject)ksp),PETSC_ERR_ARG_WRONG,"Tangent vectors must not alias");
    PetscCall(MatMult(rp,dp,rhs));PetscCall(VecScale(rhs,-1));
    PetscCall(KSPSolve(ksp,rhs,du));
    KSPConvergedReason reason;PetscCall(KSPGetConvergedReason(ksp,&reason));
    PetscCheck(reason>0,PetscObjectComm((PetscObject)ksp),PETSC_ERR_NOT_CONVERGED,"Tangent solve did not converge");
    PetscFunctionReturn(0);
}
inline PetscErrorCode petsc_adjoint_gradient(KSP ksp,Mat rp,Vec ju,Vec jp,Vec lambda,Vec gradient) {
    PetscFunctionBeginUser;
    PetscCheck(ju!=lambda&&jp!=gradient&&lambda!=gradient&&ju!=gradient,PetscObjectComm((PetscObject)ksp),PETSC_ERR_ARG_WRONG,"Adjoint vectors must not alias");
    PetscCall(KSPSolveTranspose(ksp,ju,lambda));
    KSPConvergedReason reason;PetscCall(KSPGetConvergedReason(ksp,&reason));
    PetscCheck(reason>0,PetscObjectComm((PetscObject)ksp),PETSC_ERR_NOT_CONVERGED,"Adjoint solve did not converge");
    PetscCall(MatMultTranspose(rp,lambda,gradient));PetscCall(VecAYPX(gradient,-1,jp));
    PetscFunctionReturn(0);
}
} // namespace eonopt
#endif
