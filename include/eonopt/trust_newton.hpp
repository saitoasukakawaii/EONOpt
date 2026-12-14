#pragma once
#include "eonopt/core.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace eonopt {
using TrustValueGradient=std::function<double(const Vector&,Vector&)>;
using TrustHessianAction=std::function<Vector(const Vector&,const Vector&)>;
enum class TrustStop { stationary, evaluation_limit, action_limit, iteration_limit, radius_limit };
struct TrustOptions {
    std::size_t max_iterations=200,max_evaluations=201,max_actions=5000,max_cg_iterations=100;
    double gradient_tolerance=1e-8,cg_relative_tolerance=.1;
    double initial_radius=.25,min_radius=1e-12,max_radius=10.,accept_ratio=.1;
    // Opt-in for smooth, deterministic objectives with reliable gradients.
    // This is a finite-precision polishing step, not a relaxed KKT test.
    bool roundoff_polish=false;
};
struct TrustResult {
    Vector x,gradient;
    double value=0.,projected_gradient=0.,radius=0.;
    std::size_t iterations=0,evaluations=0,actions=0,accepted=0,rejected=0,negative_curvature=0;
    TrustStop stop=TrustStop::iteration_limit;
    std::size_t roundoff_polish_steps=0;
};
namespace trust_detail {
inline void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}
inline void check(const Vector& x,std::size_t n){
    require(x.size()==n,"trust-region vector dimension");
    for(double v:x)if(!std::isfinite(v))throw std::domain_error("nonfinite trust-region vector");
}
inline double norm(const Vector& x){
    double n=0.;for(double v:x)n=std::hypot(n,v);
    if(!std::isfinite(n))throw std::domain_error("trust-region norm overflow");
    return n;
}
inline double dot(const Vector& x,const Vector& y){
    long double s=0.;for(std::size_t i=0;i<x.size();++i)s+=static_cast<long double>(x[i])*y[i];
    const auto d=static_cast<double>(s);
    if(!std::isfinite(d))throw std::domain_error("trust-region dot overflow");
    return d;
}
inline void axpy(Vector& x,double a,const Vector& y){
    for(std::size_t i=0;i<x.size();++i)x[i]+=a*y[i];
    check(x,x.size());
}
inline double projected_gradient(const Vector& x,const Vector& g,const Vector& lo,const Vector& hi){
    double n=0.;for(std::size_t i=0;i<x.size();++i){
        const double r=g[i]>0?std::min(g[i],x[i]-lo[i]):std::max(g[i],x[i]-hi[i]);
        n=std::max(n,std::abs(r));
    }return n;
}
// Distance along d to the Euclidean trust sphere; scale before the quadratic.
inline double boundary(const Vector& s,const Vector& d,double radius){
    const double dn=norm(d);require(dn>0.,"zero trust direction");
    Vector z=s,u=d;for(auto& v:z)v/=radius;for(auto& v:u)v/=dn;
    const double q=dot(z,u),sn=norm(z),gap=std::max(0.,(1.-sn)*(1.+sn));
    const double root=std::sqrt(q*q+gap);
    const double t=q>0.?gap/(root+q):root-q;
    return (radius/dn)*t;
}
struct ActionLimit {};
// Projection is nonexpansive; actual step and prediction are recomputed
// AFTER projection, not using the unprojected CG step's model reduction.
inline Vector feasible_step(const Vector& x,Vector s,const Vector& lo,const Vector& hi){
    for(std::size_t i=0;i<s.size();++i){
        const double d=std::clamp(s[i],lo[i]-x[i],hi[i]-x[i]);
        s[i]=std::clamp(x[i]+d,lo[i],hi[i])-x[i];
    }return s;
}
}
// Box-constrained, matrix-free reduced-space trust-region Newton method.
// H(x) must be a fixed symmetric linear action during one outer iteration.
// Can use exact Hessian or PSD Gauss-Newton. Uses Steihaug CG on the free
// subspace plus a projected Cauchy fallback. Stationary means first-order
// box KKT, not a second-order/local or global minimum certificate.
// Inputs and tolerances are in caller-declared (preferably scaled) coordinates.
inline TrustResult trust_newton(const TrustValueGradient& fg,const TrustHessianAction& hv,
        Vector initial,const Vector& lo,const Vector& hi,const TrustOptions& o={}){
    using namespace trust_detail;
    const auto n=initial.size();require(bool(fg)&&bool(hv)&&n>0,"missing Newton callbacks or parameters");
    check(initial,n);check(lo,n);check(hi,n);
    for(std::size_t i=0;i<n;++i)require(lo[i]<=initial[i]&&initial[i]<=hi[i]&&std::isfinite(hi[i]-lo[i]),"infeasible initial point or bounds");
    auto positive=[](double v){return std::isfinite(v)&&v>0.;};
    require(o.max_iterations&&o.max_evaluations&&o.max_actions&&o.max_cg_iterations&&positive(o.gradient_tolerance)&&
        positive(o.cg_relative_tolerance)&&o.cg_relative_tolerance<1.&&positive(o.min_radius)&&positive(o.initial_radius)&&
        positive(o.max_radius)&&o.min_radius<=o.initial_radius&&o.initial_radius<=o.max_radius&&
        positive(o.accept_ratio)&&o.accept_ratio<.25,"invalid Newton options");
    TrustResult out;out.x=std::move(initial);out.radius=o.initial_radius;
    auto evaluate=[&](const Vector& x,Vector& g){
        g.assign(n,std::numeric_limits<double>::quiet_NaN());++out.evaluations;
        const double f=fg(x,g);check(g,n);if(!std::isfinite(f))throw std::domain_error("nonfinite Newton objective");return f;
    };
    auto action=[&](const Vector& d){
        if(out.actions==o.max_actions)throw ActionLimit{};
        ++out.actions;auto y=hv(out.x,d);check(y,n);return y;
    };
    out.value=evaluate(out.x,out.gradient);
    for(;;){
        out.projected_gradient=projected_gradient(out.x,out.gradient,lo,hi);
        if(out.projected_gradient<=o.gradient_tolerance){out.stop=TrustStop::stationary;return out;}
        if(out.evaluations==o.max_evaluations){out.stop=TrustStop::evaluation_limit;return out;}
        if(out.iterations==o.max_iterations){out.stop=TrustStop::iteration_limit;return out;}
        if(out.actions==o.max_actions){out.stop=TrustStop::action_limit;return out;}
        ++out.iterations;
        Vector g=out.gradient,s(n),r(n),d(n);std::vector<bool> free(n);
        for(std::size_t i=0;i<n;++i){
            free[i]=lo[i]<hi[i]&&!(out.x[i]==lo[i]&&g[i]>0.)&&!(out.x[i]==hi[i]&&g[i]<0.);
            if(!free[i])g[i]=0.;
            r[i]=d[i]=-g[i];
        }
        try{
            const double r0=norm(r);double rr=dot(r,r);
            for(std::size_t k=0;k<o.max_cg_iterations&&rr>0.;++k){
                auto hd=action(d);for(std::size_t i=0;i<n;++i)if(!free[i])hd[i]=0.;
                const double curvature=dot(d,hd),edge=boundary(s,d,out.radius);
                if(curvature<=0.){++out.negative_curvature;axpy(s,edge,d);break;}
                const double a=rr/curvature;
                if(a>=edge){axpy(s,edge,d);break;}
                axpy(s,a,d);axpy(r,-a,hd);
                if(norm(r)<=o.cg_relative_tolerance*r0)break;
                const double next=dot(r,r);if(next<=0.)break;
                const double beta=next/rr;for(std::size_t i=0;i<n;++i)d[i]=r[i]+beta*d[i];
                check(d,n);rr=next;
            }
            s=feasible_step(out.x,std::move(s),lo,hi);
            auto predicted=[&](const Vector& step){
                if(norm(step)==0.)return 0.;
                auto hs=action(step);const double p=-dot(out.gradient,step)-.5*dot(step,hs);
                if(!std::isfinite(p))throw std::domain_error("nonfinite predicted reduction");
                return p;
            };
            double pred=predicted(s);
            // Compare with a projected steepest-descent model step. This
            // protects against an ineffective projected free-space CG step.
            Vector c=g;for(auto& v:c)v=-v;
            const double cn=norm(c);if(cn>0.){
                auto hc=action(c);const double curv=dot(c,hc);
                double t=out.radius/cn;if(curv>0.)t=std::min(t,dot(c,c)/curv);
                for(auto& v:c)v*=t;
                c=feasible_step(out.x,std::move(c),lo,hi);const double cp=predicted(c);
                if(cp>pred){s=std::move(c);pred=cp;}
            }
            if(!(pred>0.)){
                ++out.rejected;const double next=std::max(o.min_radius,.25*out.radius);
                if(next==out.radius){out.stop=TrustStop::radius_limit;return out;}out.radius=next;continue;
            }
            Vector trial=out.x,tg;axpy(trial,1.,s);
            for(std::size_t i=0;i<n;++i)trial[i]=std::clamp(trial[i],lo[i],hi[i]);
            const double f=evaluate(trial,tg),actual=out.value-f;
            const double rho=actual/pred;
            if(!std::isfinite(actual)||!std::isfinite(rho))throw std::domain_error("nonfinite trust ratio");
            const bool ordinary_accept=rho>=o.accept_ratio&&actual>0.;
            // A nonzero least-squares minimum may have a predicted decrease
            // smaller than the accuracy of its reported objective even
            // while its gradient is resolved. Do not certify descent from
            // those indistinguishable function values. For explicitly
            // opted-in smooth problems, accept only a tiny positive-model-
            // reduction step with a strongly improved projected gradient.
            // The ordinary KKT, evaluation, action and iteration gates
            // remain unchanged; neither enlarge the radius nor declare
            // convergence on the basis of this exceptional acceptance.
            bool polish=false;
            if(o.roundoff_polish&&!ordinary_accept){
                const double eps=std::numeric_limits<double>::epsilon();
                const double resolution=128.*eps*std::max({1.,std::abs(out.value),std::abs(f)});
                const double small_step=std::sqrt(eps)*std::max(1.,norm(out.x));
                polish=pred<=resolution&&std::abs(actual)<=resolution&&
                       norm(s)<=small_step&&
                       projected_gradient(trial,tg,lo,hi)<=.25*out.projected_gradient;
            }
            const double old_radius=out.radius;
            if(!polish){
                if(rho<.25)out.radius=std::max(o.min_radius,.25*out.radius);
                else if(rho>.75&&norm(s)>=.8*out.radius)out.radius=out.radius>=.5*o.max_radius?o.max_radius:2.*out.radius;
            }
            if(ordinary_accept||polish){
                out.x=std::move(trial);out.gradient=std::move(tg);out.value=f;++out.accepted;
                if(polish)++out.roundoff_polish_steps;
            }else{
                ++out.rejected;
                if(out.radius==old_radius&&out.radius==o.min_radius){out.stop=TrustStop::radius_limit;return out;}
            }
        }catch(const ActionLimit&){out.stop=TrustStop::action_limit;return out;}
    }
}
} // namespace eonopt
