#pragma once
#include "eonopt/core.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace eonopt {
// Local Gaussian precision H = J^T W J + Q, in one declared coordinate
// system. Caller guarantees a fixed linear symmetric positive definite action.
// Diagonal is a positive approximation of diag(H), NOT its reciprocal.
struct PrecisionOptions {
    std::size_t max_iterations=200;
    double relative_tolerance=1e-10, absolute_tolerance=0.;
    Vector diagonal;
};
struct PrecisionSolve {
    Vector solution;
    std::size_t iterations=0, actions=0;
    double residual_norm=0.;
    bool converged=false;
};
namespace precision_detail {
inline void require(bool ok,const char* message){if(!ok)throw std::invalid_argument(message);}
inline void check(const Vector& x,std::size_t n){
    require(x.size()==n,"precision vector dimension");
    for(double a:x)if(!std::isfinite(a))throw std::domain_error("nonfinite precision vector");
}
inline double norm(const Vector& x){
    double s=0.;for(double a:x)s=std::hypot(s,a);
    if(!std::isfinite(s))throw std::domain_error("precision norm overflow");
    return s;
}
inline double inner(const Vector& x,const Vector& y){
    long double s=0.;for(std::size_t i=0;i<x.size();++i)s+=static_cast<long double>(x[i])*y[i];
    const double v=static_cast<double>(s);
    if(!std::isfinite(v))throw std::domain_error("precision inner product overflow");
    return v;
}
inline Vector precondition(Vector r,const Vector& d){
    if(!d.empty())for(std::size_t i=0;i<r.size();++i)r[i]/=d[i];
    check(r,r.size());return r;
}
}
// Zero initial guess, O(n) vector storage, no dense precision/covariance.
// Audit true residual using a fresh action before declaring convergence;
// restart from the audited residual if recursive residual drift is detected.
inline PrecisionSolve solve_precision(const Model& H,const Vector& b,const PrecisionOptions& o={}){
    using namespace precision_detail;
    const auto n=b.size();
    require(bool(H)&&n>0&&o.max_iterations>0&&std::isfinite(o.relative_tolerance)&&
        o.relative_tolerance>0&&o.relative_tolerance<1&&std::isfinite(o.absolute_tolerance)&&o.absolute_tolerance>=0,
        "invalid precision solve options");check(b,n);
    if(!o.diagonal.empty()){check(o.diagonal,n);for(double d:o.diagonal)require(d>0,"positive precision diagonal required");}
    PrecisionSolve out;out.solution.assign(n,0.);Vector r=b;
    const double target=std::max(o.absolute_tolerance,o.relative_tolerance*norm(b));
    out.residual_norm=norm(r);
    if(out.residual_norm<=target){out.converged=true;return out;}
    auto action=[&](const Vector& x){auto y=H(x);++out.actions;check(y,n);return y;};
    auto audit=[&](){auto y=action(out.solution);for(std::size_t i=0;i<n;++i)r[i]=b[i]-y[i];check(r,n);out.residual_norm=norm(r);out.converged=out.residual_norm<=target;};
    auto z=precondition(r,o.diagonal),p=z;double rz=inner(r,z);
    for(std::size_t k=0;k<o.max_iterations;++k){
        if(!(rz>0))throw std::domain_error("nonpositive preconditioned residual");
        auto ap=action(p);const double pap=inner(p,ap);
        if(!(pap>0))throw std::domain_error("nonpositive precision curvature");
        const double a=rz/pap;
        if(!std::isfinite(a)||a<=0)throw std::domain_error("invalid precision step");
        for(std::size_t i=0;i<n;++i){out.solution[i]+=a*p[i];r[i]-=a*ap[i];}
        check(out.solution,n);check(r,n);++out.iterations;
        out.residual_norm=norm(r);
        if(out.residual_norm<=target||out.iterations==o.max_iterations){
            audit();if(out.converged||out.iterations==o.max_iterations)return out;
            z=precondition(r,o.diagonal);p=z;rz=inner(r,z);continue;
        }
        z=precondition(r,o.diagonal);const double next=inner(r,z);
        const double beta=next/rz;
        if(!(next>0)||!std::isfinite(beta))throw std::domain_error("invalid precision recurrence");
        for(std::size_t i=0;i<n;++i)p[i]=z[i]+beta*p[i];
        check(p,n);rz=next;
    }
    return out;
}
struct LaplaceVariance { double variance; PrecisionSolve solve; };
// Delta-method variance of a scalar functional with gradient g. This is
// a local unconstrained Gaussian approximation, not a bounded posterior.
inline LaplaceVariance laplace_variance(const Model& H,const Vector& g,const PrecisionOptions& o={}){
    auto s=solve_precision(H,g,o);
    if(!s.converged)throw std::runtime_error("posterior precision solve did not converge");
    double v=precision_detail::inner(g,s.solution);
    if(v<0)throw std::domain_error("negative functional variance");
    return {v,std::move(s)};
}
struct LaplaceDiagonal {
    Vector estimate, sampling_standard_error;
    std::size_t probes=0, actions=0;
    double max_residual_norm=0.;
};
// Hutchinson diagonal estimator of H^{-1}; O(n) storage. Sampling SE is
// not a bound on numerical solve error. Negative finite estimates are
// retained, not clipped or presented as physical marginal variances.
inline LaplaceDiagonal laplace_diagonal(const Model& H,std::size_t n,std::size_t probes,
                                       std::uint64_t seed,const PrecisionOptions& o={}){
    using namespace precision_detail;
    require(n>0&&probes>=2,"at least two posterior diagonal probes required");
    LaplaceDiagonal out{Vector(n),Vector(n)};Vector m2(n),z(n);std::mt19937_64 rng(seed);
    for(std::size_t k=0;k<probes;++k){
        for(double& a:z)a=(rng()&1u)?1.:-1.;
        auto s=solve_precision(H,z,o);
        if(!s.converged)throw std::runtime_error("posterior diagonal precision solve did not converge");
        if(s.actions>std::numeric_limits<std::size_t>::max()-out.actions)throw std::overflow_error("posterior action count overflow");
        out.actions+=s.actions;out.max_residual_norm=std::max(out.max_residual_norm,s.residual_norm);++out.probes;
        const double count=static_cast<double>(out.probes);
        for(std::size_t i=0;i<n;++i){
            const double a=z[i]*s.solution[i],delta=a-out.estimate[i];
            out.estimate[i]+=delta/count;m2[i]+=delta*(a-out.estimate[i]);
        }
        check(out.estimate,n);check(m2,n);
    }
    for(std::size_t i=0;i<n;++i)out.sampling_standard_error[i]=std::sqrt(std::max(0.,m2[i])/static_cast<double>(probes-1)/static_cast<double>(probes));
    check(out.sampling_standard_error,n);return out;
}
} // namespace eonopt
