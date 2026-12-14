#include "eonopt/core.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>
#include <utility>

namespace eonopt {
namespace {
void require(bool ok, const char* msg) { if (!ok) throw std::invalid_argument(msg); }
void finite(const Vector& x) { for (double v : x) if (!std::isfinite(v)) throw std::domain_error("nonfinite value"); }
void unit_point(const Vector& x, std::size_t n) {
    require(x.size() == n, "parameter dimension mismatch");
    for (double v : x) require(std::isfinite(v) && v >= 0 && v <= 1, "coordinate outside [0,1]");
}
std::size_t product(std::size_t n, std::size_t d) {
    if (d && n > std::numeric_limits<std::size_t>::max() / d) throw std::length_error("design size overflow");
    return n*d;
}
void preflight(const Evaluator& e, std::size_t n) { if (e.remaining() < n) throw BudgetExhausted(); }
class Random {
    std::mt19937_64 rng_;
public:
    explicit Random(std::uint64_t seed) : rng_(seed) {}
    double unit() { return static_cast<double>(rng_() >> 11) * 0x1p-53; }
    std::size_t index(std::size_t bound) {
        auto b = static_cast<std::uint64_t>(bound);
        auto threshold = (std::uint64_t{0}-b)%b;
        std::uint64_t x; do { x=rng_(); } while (x<threshold);
        return static_cast<std::size_t>(x%b);
    }
    void shuffle(std::vector<std::size_t>& p) {
        for (std::size_t i=p.size(); i>1; --i) std::swap(p[i-1],p[index(i)]);
    }
};
struct Moments {
    std::size_t n=0;
    long double mean=0, m2=0;
    void add(long double x) { ++n; const auto dx=x-mean; mean+=dx/n; m2+=dx*(x-mean); }
};
double checked(long double x) {
    const auto v=static_cast<double>(x);
    if (!std::isfinite(v)) throw std::overflow_error("nonfinite numerical result");
    return v;
}
void options(const OptimizeOptions& o) {
    require(o.max_evaluations>0 && std::isfinite(o.initial_step) && std::isfinite(o.step_tolerance)
            && o.step_tolerance>0 && o.step_tolerance<o.initial_step && o.initial_step<=1,
            "invalid optimization options");
}
} // namespace

ParameterSpace::ParameterSpace(std::vector<Parameter> parameters) : parameters_(std::move(parameters)) {
    require(!parameters_.empty(),"empty parameter space");
    std::set<std::string> names;
    for (const auto& p : parameters_) {
        require(!p.name.empty() && names.insert(p.name).second,"empty or duplicate parameter name");
        require(std::isfinite(p.lower) && std::isfinite(p.upper) && p.lower<p.upper,
                "invalid parameter bounds");
        if (p.scale==Scale::logarithmic) {
            require(p.lower>0 && std::log(p.upper)>std::log(p.lower),"invalid log bounds");
        } else {
            require(p.scale==Scale::linear && std::isfinite(p.upper-p.lower),"invalid linear bounds");
        }
    }
}
Vector ParameterSpace::normalize(const Vector& x) const {
    require(x.size()==size(),"parameter dimension mismatch"); Vector u(size());
    for (std::size_t i=0;i<size();++i) {
        const auto& p=parameters_[i];
        require(std::isfinite(x[i]) && x[i]>=p.lower && x[i]<=p.upper,"physical coordinate outside bounds");
        if (x[i]==p.lower) u[i]=0;
        else if (x[i]==p.upper) u[i]=1;
        else if (p.scale==Scale::logarithmic) u[i]=(std::log(x[i])-std::log(p.lower))/(std::log(p.upper)-std::log(p.lower));
        else u[i]=(x[i]-p.lower)/(p.upper-p.lower);
        u[i]=std::clamp(u[i],0.0,1.0); // arithmetic roundoff only, inputs already checked
    }
    return u;
}
Vector ParameterSpace::denormalize(const Vector& u) const {
    unit_point(u,size()); Vector x(size());
    for (std::size_t i=0;i<size();++i) {
        const auto& p=parameters_[i];
        if (u[i]==0) x[i]=p.lower;
        else if (u[i]==1) x[i]=p.upper;
        else if (p.scale==Scale::logarithmic) x[i]=std::exp(std::log(p.lower)+u[i]*(std::log(p.upper)-std::log(p.lower)));
        else x[i]=p.lower+u[i]*(p.upper-p.lower);
        if (!std::isfinite(x[i])) throw std::overflow_error("parameter transform overflow");
        x[i]=std::clamp(x[i],p.lower,p.upper);
    }
    return x;
}
Vector ParameterSpace::physical_per_unit(const Vector& u) const {
    Vector x=denormalize(u);
    for (std::size_t i=0;i<size();++i) {
        const auto& p=parameters_[i];
        x[i]=p.scale==Scale::logarithmic ? x[i]*(std::log(p.upper)-std::log(p.lower)) : p.upper-p.lower;
        if (!std::isfinite(x[i]) || x[i]<=0) throw std::overflow_error("unrepresentable transform derivative");
    }
    return x;
}
Evaluator::Evaluator(ParameterSpace space, Model model, std::size_t limit)
    : space_(std::move(space)),model_(std::move(model)),limit_(limit) { require(bool(model_),"empty model"); }
Vector Evaluator::evaluate(const Vector& unit) {
    const auto x=space_.denormalize(unit);
    if (calls_==limit_) throw BudgetExhausted();
    ++calls_; // failed attempts count, invalid coordinates do not
    auto y=model_(x);
    if (y.empty() || (outputs_ && y.size()!=outputs_)) throw std::domain_error("model output dimension changed or empty");
    finite(y); outputs_=y.size(); return y;
}
double Evaluator::scalar(const Vector& unit) {
    auto y=evaluate(unit); if(y.size()!=1) throw std::domain_error("scalar response required"); return y[0];
}
Model scalar_model(ScalarModel f) {
    require(bool(f),"empty scalar model"); return [f=std::move(f)](const Vector& x){ return Vector{f(x)}; };
}
Model weighted_residual(Model prediction,Vector obs,Vector sigma) {
    require(bool(prediction) && !obs.empty() && obs.size()==sigma.size(),"invalid least-squares data");
    finite(obs); for(double s:sigma) require(std::isfinite(s)&&s>0,"sigma must be positive");
    return [f=std::move(prediction),obs=std::move(obs),sigma=std::move(sigma)](const Vector& x){
        auto y=f(x); if(y.size()!=obs.size()) throw std::domain_error("prediction dimension mismatch");
        finite(y); for(std::size_t i=0;i<y.size();++i) y[i]=checked((static_cast<long double>(y[i])-obs[i])/sigma[i]);
        return y;
    };
}
double least_squares_cost(const Vector& r) {
    require(!r.empty(),"empty residual"); finite(r); long double s=0;
    for(double v:r) s+=static_cast<long double>(v)*v/2;
    return checked(s);
}
Matrix latin_hypercube(const ParameterSpace& space,std::size_t n,std::uint64_t seed) {
    require(n>0,"empty sampling design"); product(n,space.size());
    Matrix x(n,Vector(space.size())); Random random(seed); std::vector<std::size_t> perm(n);
    for(std::size_t j=0;j<space.size();++j) {
        std::iota(perm.begin(),perm.end(),std::size_t{0}); random.shuffle(perm);
        for(std::size_t i=0;i<n;++i) x[i][j]=(static_cast<double>(perm[i])+random.unit())/static_cast<double>(n);
    }
    return x;
}
SobolDesign::SobolDesign(const ParameterSpace& s,std::size_t n,std::uint64_t seed) {
    require(n>=2,"Sobol base size must be at least two");
    if(s.size()>std::numeric_limits<std::size_t>::max()-2) throw std::length_error("dimension overflow");
    size_=product(n,s.size()+2); a_=Matrix(n,Vector(s.size())); b_=a_;
    Random random(seed);
    for(std::size_t i=0;i<n;++i) for(std::size_t j=0;j<s.size();++j) { a_[i][j]=random.unit(); b_[i][j]=random.unit(); }
}
Vector SobolDesign::point(std::size_t row) const {
    if(row>=size_) throw std::out_of_range("Sobol row");
    const auto n=base_size(), block=row/n, i=row%n;
    if(block==0) return a_[i];
    if(block==1) return b_[i];
    auto x=a_[i]; x[block-2]=b_[i][block-2]; return x;
}
Vector evaluate_sobol(Evaluator& e,const SobolDesign& design) {
    require(e.space().size()==design.dimension(),"design dimension mismatch"); preflight(e,design.size());
    Vector y; y.reserve(design.size()); for(std::size_t i=0;i<design.size();++i) y.push_back(e.scalar(design.point(i))); return y;
}
SobolResult sobol_jansen(const SobolDesign& d,const Vector& y) {
    require(y.size()==d.size(),"Sobol output size mismatch"); finite(y);
    const auto n=d.base_size(); Moments m;
    for(std::size_t i=0;i<2*n;++i) m.add(y[i]);
    const auto var=m.m2/m.n;
    if(!(var>0) || !std::isfinite(var)) throw std::domain_error("Sobol variance is zero or nonfinite");
    SobolResult r{Vector(d.dimension()),Vector(d.dimension()),checked(var),y.size()};
    if(r.variance==0) throw std::underflow_error("Sobol variance underflow");
    for(std::size_t j=0;j<d.dimension();++j) {
        long double first=0,total=0;
        for(std::size_t i=0;i<n;++i) {
            const long double ab=y[(j+2)*n+i], da=static_cast<long double>(y[i])-ab, db=static_cast<long double>(y[n+i])-ab;
            first+=db*db; total+=da*da;
        }
        r.first[j]=checked(1-first/(2*n*var)); r.total[j]=checked(total/(2*n*var));
    }
    return r; // statistical estimates intentionally not clamped
}
MorrisResult morris(Evaluator& e,std::size_t trajectories,unsigned levels,std::uint64_t seed) {
    require(trajectories>=2 && levels>=4 && levels%2==0,"Morris requires >=2 trajectories and even levels >=4");
    const auto d=e.space().size(), expected=product(trajectories,d+1); preflight(e,expected);
    const unsigned jump=levels/2; const double denom=levels-1;
    Random random(seed); std::vector<Moments> stats(d),abs_stats(d); std::vector<std::size_t> order(d);
    for(std::size_t k=0;k<trajectories;++k) {
        Vector u(d),next(d); std::iota(order.begin(),order.end(),std::size_t{0}); random.shuffle(order);
        for(std::size_t j=0;j<d;++j) {
            const auto lo=random.index(levels-jump), hi=lo+jump;
            const bool up=random.index(2)!=0;
            u[j]=static_cast<double>(up?lo:hi)/denom; next[j]=static_cast<double>(up?hi:lo)/denom;
        }
        double before=e.scalar(u);
        for(auto j:order) {
            const double delta=next[j]-u[j]; u[j]=next[j]; const double after=e.scalar(u);
            const auto ee=(static_cast<long double>(after)-before)/delta;
            stats[j].add(ee); abs_stats[j].add(std::abs(ee)); before=after;
        }
    }
    MorrisResult r{Vector(d),Vector(d),Vector(d),expected};
    for(std::size_t j=0;j<d;++j) {
        r.mean[j]=checked(stats[j].mean); r.mean_absolute[j]=checked(abs_stats[j].mean);
        r.standard_deviation[j]=checked(std::sqrt(std::max(0.0L,stats[j].m2/(trajectories-1))));
    }
    return r;
}
Matrix jacobian_from_baseline(Evaluator& e,const Vector& u,const Vector& y,double step,bool physical) {
    unit_point(u,e.space().size()); require(!y.empty() && std::isfinite(step)&&step>0&&step<=0.5,"invalid derivative arguments"); finite(y);
    preflight(e,product(2,u.size())); Matrix J(y.size(),Vector(u.size()));
    const auto dx=physical?e.space().physical_per_unit(u):Vector(u.size(),1.0);
    for(std::size_t j=0;j<u.size();++j) {
        Vector a=u,b=u; // central stencil if possible, else second-order one-sided
        if(u[j]>=step && 1-u[j]>=step) { a[j]=u[j]-step; b[j]=u[j]+step; }
        else {
            const double h=std::min(step, (u[j]<=0.5?1-u[j]:u[j])/2);
            const double signed_h=u[j]<=0.5?h:-h;
            a[j]=u[j]+signed_h; b[j]=std::clamp(u[j]+2*signed_h,0.0,1.0);
        }
        const long double h1=static_cast<long double>(a[j])-u[j], h2=static_cast<long double>(b[j])-u[j];
        if(h1==0||h2==0||h1==h2) throw std::invalid_argument("derivative perturbation not representable");
        auto ya=e.evaluate(a),yb=e.evaluate(b);
        if(ya.size()!=y.size()||yb.size()!=y.size()) throw std::domain_error("derivative output mismatch");
        for(std::size_t i=0;i<y.size();++i) {
            // Quadratic interpolant derivative, valid for unequal signed offsets.
            const auto slope1=(static_cast<long double>(ya[i])-y[i])/h1;
            const auto slope2=(static_cast<long double>(yb[i])-y[i])/h2;
            J[i][j]=checked(((h2*slope1-h1*slope2)/(h2-h1))/dx[j]);
        }
    }
    return J;
}
Matrix jacobian(Evaluator& e,const Vector& u,double step,bool physical) {
    unit_point(u,e.space().size()); require(std::isfinite(step)&&step>0&&step<=0.5,"invalid derivative step");
    preflight(e,product(2,u.size())+1); auto y=e.evaluate(u); return jacobian_from_baseline(e,u,y,step,physical);
}
const char* to_string(StopReason r) noexcept {
    switch(r) { case StopReason::converged:return "converged"; case StopReason::evaluation_limit:return "evaluation_limit";
        case StopReason::iteration_limit:return "iteration_limit"; case StopReason::roundoff_limited:return "roundoff_limited";
        default:return "failed"; }
}
OptimizeResult pattern_search(const ParameterSpace& s,const ScalarModel& f,const Vector& initial,const OptimizeOptions& o) {
    options(o); auto u=s.normalize(initial); Evaluator e(s,scalar_model(f),o.max_evaluations);
    double value=e.scalar(u),step=o.initial_step;
    while(step>o.step_tolerance) {
        Vector best=u; double best_value=value;
        for(std::size_t j=0;j<u.size();++j) for(double sign:{-1.0,1.0}) {
            auto candidate=u; candidate[j]=std::clamp(u[j]+sign*step,0.0,1.0);
            if(candidate[j]==u[j]) continue;
            if(!e.remaining()) return {s.denormalize(best),best_value,e.calls(),StopReason::evaluation_limit,"budget exhausted"};
            const auto v=e.scalar(candidate); if(v<best_value) {best=std::move(candidate);best_value=v;}
        }
        if(best_value<value) {u=std::move(best);value=best_value;}
        else step*=0.5;
    }
    return {s.denormalize(u),value,e.calls(),StopReason::converged,"coordinate poll step tolerance reached; local result"};
}
} // namespace eonopt
