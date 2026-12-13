#pragma once
#include "eonopt/advanced.hpp"
#ifdef EONOPT_HAS_SUNDIALS
namespace eonopt {
using OdeRhs=std::function<Vector(double,const Vector&,const Vector&)>;
using OdeJacobian=std::function<std::pair<Matrix,Matrix>(double,const Vector&,const Vector&)>;
struct CvodesResult { Vector state; Matrix sensitivity; };
// CVODES BDF forward sensitivity integration with analytic state/parameter
// RHS Jacobians. Initial sensitivities are supplied explicitly.
CvodesResult cvodes_forward(const OdeRhs&,const OdeJacobian&,const Vector& initial,
    const Vector& parameter,const Matrix& initial_sensitivity,double t0,double t1,
    double rtol=1e-9,double atol=1e-11);
}
#endif
