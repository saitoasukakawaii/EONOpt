#pragma once
#include "eonopt/advanced.hpp"

namespace eonopt {
#ifdef EONOPT_HAS_IPOPT
// Objective in row zero; constraint values and physical Jacobian rows thereafter.
using ValueJacobian = std::function<std::pair<Vector,Matrix>(const Vector&)>;
struct ConstrainedResult {
    OptimizeResult optimization;
    Vector constraints;
    double max_violation;
};
ConstrainedResult optimize_ipopt(const ParameterSpace&,const ValueJacobian&,const Vector& initial,
                                  const Vector& constraint_lower,const Vector& constraint_upper,
                                  std::size_t max_evaluations=1000,int max_iterations=200,double tolerance=1e-7);
#endif
#ifdef EONOPT_HAS_PAGMO
struct ParetoResult { Matrix parameters, objectives; std::size_t evaluations; };
ParetoResult optimize_nsga2(const ParameterSpace&,const Model&,std::size_t objectives,
                           unsigned population,unsigned generations,unsigned seed,std::size_t max_evaluations);
#endif
} // namespace eonopt

#ifdef EONOPT_HAS_PETSC
#include <petsctao.h>
namespace eonopt {
// Caller owns and initializes PETSc, vectors and context. Callback is collective
// on the same communicator and must not throw across the C ABI. Vectors remain distributed.
using TaoValueGradient = PetscErrorCode(*)(Tao,Vec,PetscReal*,Vec,void*);
struct TaoResult { PetscInt iterations; PetscReal objective,gradient_norm; TaoConvergedReason reason; };
TaoResult optimize_tao(Vec x,Vec lower,Vec upper,TaoValueGradient callback,void* context,
                       PetscInt max_evaluations=1000,PetscInt max_iterations=200);
} // namespace eonopt
#endif
