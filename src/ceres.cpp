#include "eonopt/backends.hpp"
#include <ceres/ceres.h>
#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>

namespace eonopt {
namespace {
class ResidualCost final : public ceres::CostFunction {
public:
    ResidualCost(Evaluator& evaluator,std::size_t n,std::size_t m,double h):e_(evaluator),n_(n),m_(m),h_(h) {
        set_num_residuals(static_cast<int>(m)); mutable_parameter_block_sizes()->push_back(static_cast<int>(n));
    }
    bool Evaluate(double const* const* p,double* r,double** jac) const override {
        if(failure||budget) return false;
        try {
            Vector u(p[0],p[0]+n_); auto y=e_.evaluate(u);
            if(y.size()!=m_) throw std::domain_error("Ceres residual dimension mismatch");
            const auto value=least_squares_cost(y);
            if(value<best_cost) { best_cost=value; best=u; }
            std::copy(y.begin(),y.end(),r);
            if(jac&&jac[0]) {
                const auto J=jacobian_from_baseline(e_,u,y,h_);
                for(std::size_t i=0;i<m_;++i) std::copy(J[i].begin(),J[i].end(),jac[0]+i*n_);
            }
            return true;
        } catch(const BudgetExhausted&) { budget=true; }
        catch(...) { failure=std::current_exception(); }
        return false;
    }
    mutable std::exception_ptr failure{};
    mutable bool budget=false;
    mutable Vector best;
    mutable double best_cost=std::numeric_limits<double>::infinity();
private:
    Evaluator& e_; std::size_t n_,m_; double h_;
};
}
OptimizeResult calibrate_ceres(const ParameterSpace& s,const Model& residuals,std::size_t count,
                               const Vector& initial,const CeresOptions& o) {
    const auto imax=static_cast<std::size_t>(std::numeric_limits<int>::max());
    if(!count||count>imax||s.size()>imax||o.max_evaluations==0||o.max_iterations<=0||
       !std::isfinite(o.derivative_step)||o.derivative_step<=0||o.derivative_step>0.5) throw std::invalid_argument("invalid Ceres options");
    auto u=s.normalize(initial); Evaluator e(s,residuals,o.max_evaluations);
    auto cost=std::make_unique<ResidualCost>(e,s.size(),count,o.derivative_step);
    ceres::Problem::Options po; po.cost_function_ownership=ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(po); problem.AddResidualBlock(cost.get(),nullptr,u.data());
    for(std::size_t j=0;j<s.size();++j) { problem.SetParameterLowerBound(u.data(),static_cast<int>(j),0); problem.SetParameterUpperBound(u.data(),static_cast<int>(j),1); }
    ceres::Solver::Options options; options.num_threads=1; options.max_num_iterations=o.max_iterations;
    options.linear_solver_type=ceres::DENSE_QR; options.logging_type=ceres::SILENT;
    options.function_tolerance=1e-12; options.gradient_tolerance=1e-12; options.parameter_tolerance=1e-10;
    ceres::Solver::Summary summary; ceres::Solve(options,&problem,&summary);
    if(cost->failure) std::rethrow_exception(cost->failure);
    if(cost->best.empty()) throw std::runtime_error("Ceres produced no valid evaluation");
    StopReason reason=StopReason::failed;
    if(cost->budget) reason=StopReason::evaluation_limit;
    else if(summary.termination_type==ceres::CONVERGENCE||summary.termination_type==ceres::USER_SUCCESS) reason=StopReason::converged;
    else if(summary.termination_type==ceres::NO_CONVERGENCE) reason=StopReason::iteration_limit;
    return {s.denormalize(cost->best),cost->best_cost,e.calls(),reason,summary.BriefReport()};
}
} // namespace eonopt
