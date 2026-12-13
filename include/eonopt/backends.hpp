#pragma once
#include "eonopt/core.hpp"

namespace eonopt {
#ifdef EONOPT_HAS_NLOPT
enum class NLoptMethod { cobyla, nelder_mead };
OptimizeResult optimize_nlopt(const ParameterSpace&, const ScalarModel&, const Vector& initial,
                              const OptimizeOptions& = {}, NLoptMethod = NLoptMethod::cobyla);
#endif
#ifdef EONOPT_HAS_CERES
struct CeresOptions { std::size_t max_evaluations = 10000; int max_iterations = 100; double derivative_step = 1e-5; };
OptimizeResult calibrate_ceres(const ParameterSpace&, const Model& residuals, std::size_t residual_count,
                               const Vector& initial, const CeresOptions& = {});
#endif
#ifdef EONOPT_HAS_OPENTURNS
// Uses exactly the native design and raw model responses, not another model run.
SobolResult sobol_openturns(const SobolDesign&, const Vector& outputs);
#endif
} // namespace eonopt
