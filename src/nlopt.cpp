#include "eonopt/backends.hpp"
#include <nlopt.h>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <type_traits>

namespace eonopt {
namespace {
struct Context {
    Evaluator& evaluator; nlopt_opt opt; std::exception_ptr failure{};
    Vector best; double value=std::numeric_limits<double>::infinity(); bool budget=false;
};
double callback(unsigned n,const double* x,double* grad,void* ptr) noexcept {
    auto& c=*static_cast<Context*>(ptr);
    try {
        if(grad) throw std::logic_error("gradient not available");
        Vector u(x,x+n); auto value=c.evaluator.scalar(u);
        if(value<c.value) { c.best=std::move(u); c.value=value; }
        return value;
    } catch(const BudgetExhausted&) { c.budget=true; }
    catch(...) { c.failure=std::current_exception(); }
    nlopt_force_stop(c.opt); return std::numeric_limits<double>::infinity();
}
void check(nlopt_result r) { if(r<0) throw std::runtime_error("NLopt setup failed: "+std::to_string(r)); }
struct Deleter { void operator()(nlopt_opt o) const { nlopt_destroy(o); } };
}
OptimizeResult optimize_nlopt(const ParameterSpace& s,const ScalarModel& f,const Vector& initial,
                              const OptimizeOptions& o,NLoptMethod method) {
    if(o.max_evaluations==0||o.max_evaluations>static_cast<std::size_t>(std::numeric_limits<int>::max())||
       s.size()>std::numeric_limits<unsigned>::max()||!std::isfinite(o.initial_step)||!std::isfinite(o.step_tolerance)||
       !(o.step_tolerance>0&&o.step_tolerance<o.initial_step&&o.initial_step<=1)) throw std::invalid_argument("invalid NLopt options");
    auto u=s.normalize(initial); Evaluator e(s,scalar_model(f),o.max_evaluations);
    nlopt_algorithm algo;
    switch(method) { case NLoptMethod::cobyla:algo=NLOPT_LN_COBYLA;break; case NLoptMethod::nelder_mead:algo=NLOPT_LN_NELDERMEAD;break; default:throw std::invalid_argument("unknown NLopt method"); }
    std::unique_ptr<std::remove_pointer_t<nlopt_opt>,Deleter> opt(nlopt_create(algo,static_cast<unsigned>(s.size())));
    if(!opt) throw std::runtime_error("cannot create NLopt optimizer");
    Context c{e,opt.get(),{}, {},std::numeric_limits<double>::infinity(),false};
    check(nlopt_set_lower_bounds1(opt.get(),0)); check(nlopt_set_upper_bounds1(opt.get(),1));
    check(nlopt_set_initial_step1(opt.get(),o.initial_step)); check(nlopt_set_xtol_abs1(opt.get(),o.step_tolerance));
    check(nlopt_set_maxeval(opt.get(),static_cast<int>(o.max_evaluations))); check(nlopt_set_min_objective(opt.get(),callback,&c));
    double value=0; const auto status=nlopt_optimize(opt.get(),u.data(),&value);
    if(c.failure) std::rethrow_exception(c.failure);
    if(c.best.empty()) throw std::runtime_error("NLopt produced no valid evaluation");
    StopReason reason=StopReason::failed;
    if(c.budget||status==NLOPT_MAXEVAL_REACHED) reason=StopReason::evaluation_limit;
    else if(status==NLOPT_ROUNDOFF_LIMITED) reason=StopReason::roundoff_limited;
    else if(status>0) reason=StopReason::converged;
    return {s.denormalize(c.best),c.value,e.calls(),reason,"NLopt status "+std::to_string(status)};
}
} // namespace eonopt
