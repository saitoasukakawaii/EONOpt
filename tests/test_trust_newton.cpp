#include "eonopt/trust_newton.hpp"
#include <iostream>
using namespace eonopt;
namespace {
void gate(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
template<class F>void rejects(F f){bool yes=false;try{f();}catch(const std::exception&){yes=true;}gate(yes,"expected rejection");}
void quadratic(){
    std::size_t evaluations=0,actions=0;
    TrustValueGradient fg=[&](const Vector& x,Vector& g){
        ++evaluations;const double a=x[0]-2.,b=x[1]+1.;g={4*a+b,a+3*b};return .5*(a*g[0]+b*g[1]);
    };
    TrustHessianAction h=[&](const Vector&,const Vector& d){++actions;return Vector{4*d[0]+d[1],d[0]+3*d[1]};};
    TrustOptions o;o.cg_relative_tolerance=1e-12;
    auto a=trust_newton(fg,h,{0.,0.},{-5.,-5.},{5.,5.},o);
    gate(a.stop==TrustStop::stationary&&std::abs(a.x[0]-2.)<1e-9&&std::abs(a.x[1]+1.)<1e-9,"interior quadratic optimum");
    gate(a.evaluations==evaluations&&a.actions==actions&&a.accepted+a.rejected==a.iterations,"callback accounting");
    evaluations=actions=0;
    auto b=trust_newton(fg,h,{0.,0.},{-3.,-3.},{1.,3.},o);
    gate(b.stop==TrustStop::stationary&&b.x[0]==1.&&std::abs(b.x[1]+2./3)<1e-8&&b.gradient[0]<0.,"coupled bound KKT");
    gate(b.evaluations==evaluations&&b.actions==actions,"bounded callback accounting");
    std::cout<<"QUADRATIC value="<<a.value<<" bounded="<<b.value<<" projected="<<b.projected_gradient<<'\n';
    auto fixed=trust_newton(fg,h,{0.,0.},{0.,0.},{0.,0.},o);
    gate(fixed.stop==TrustStop::stationary&&fixed.actions==0&&fixed.evaluations==1,"fixed variables");
    o.max_actions=1;auto limited=trust_newton(fg,h,{0.,0.},{-5.,-5.},{5.,5.},o);
    gate(limited.stop==TrustStop::action_limit&&limited.actions==1&&limited.evaluations==1&&limited.x==Vector({0.,0.}),"action budget");
    o.max_actions=100;o.max_evaluations=1;
    limited=trust_newton(fg,h,{0.,0.},{-5.,-5.},{5.,5.},o);
    gate(limited.stop==TrustStop::evaluation_limit&&limited.evaluations==1&&limited.actions==0,"evaluation budget");
}
void negative_curvature(){
    TrustValueGradient fg=[](const Vector& x,Vector& g){g={-x[0],x[1]};return .5*(-x[0]*x[0]+x[1]*x[1]);};
    auto a=trust_newton(fg,[](const Vector&,const Vector& d){return Vector{-d[0],d[1]};},{.1,0.},{-1.,-1.},{1.,1.});
    gate(a.stop==TrustStop::stationary&&a.x[0]==1.&&a.negative_curvature>0&&a.value==-.5,"negative curvature trust boundary");
}
void roundoff_polishing(){
    // The reduction from this point to the exact minimizer is 2e-17,
    // below one ulp of the nonzero objective. Gradients are still resolved.
    const double center=.5,start=center-1e-10,curvature=4000.,offset=1.447;
    const Vector lo{0.},hi{1.};
    TrustValueGradient fg=[&](const Vector& x,Vector& g){
        const double d=x[0]-center;g={curvature*d};return offset+.5*curvature*d*d;
    };
    TrustHessianAction h=[&](const Vector&,const Vector& v){return Vector{curvature*v[0]};};
    TrustOptions o;
    const auto old=trust_newton(fg,h,{start},lo,hi,o);
    gate(old.stop==TrustStop::radius_limit&&old.projected_gradient>o.gradient_tolerance&&
         old.roundoff_polish_steps==0,"default strict descent remains unchanged");
    o.roundoff_polish=true;
    auto polished=trust_newton(fg,h,{start},lo,hi,o);
    gate(polished.stop==TrustStop::stationary&&polished.projected_gradient<=o.gradient_tolerance&&
         polished.x[0]==center&&polished.roundoff_polish_steps==1&&polished.evaluations==2,
         "resolved gradient polish at indistinguishable objective");
    // An objective difference of one ulp need not have a reliable sign.
    TrustValueGradient noisy=[&](const Vector& x,Vector& g){
        const double value=fg(x,g);
        return x[0]>=center?std::nextafter(value,std::numeric_limits<double>::infinity()):value;
    };
    polished=trust_newton(noisy,h,{start},lo,hi,o);
    gate(polished.stop==TrustStop::stationary&&polished.roundoff_polish_steps==1&&
         polished.projected_gradient<=o.gradient_tolerance,"one-ulp objective perturbation");
    // A materially uphill trial, or a flat objective without a resolved
    // gradient improvement, must still be rejected.
    TrustValueGradient uphill=[&](const Vector& x,Vector& g){
        const double value=fg(x,g);return x[0]>start?value+1e-6:value;
    };
    const auto rejected=trust_newton(uphill,h,{start},lo,hi,o);
    gate(rejected.stop==TrustStop::radius_limit&&rejected.x[0]==start&&
         rejected.roundoff_polish_steps==0,"reject material objective increase");
    const auto flat=trust_newton([](const Vector&,Vector& g){g={-4e-7};return 1.;},
                                 h,{start},lo,hi,o);
    gate(flat.stop==TrustStop::radius_limit&&flat.roundoff_polish_steps==0,
         "reject unresolved projected gradient improvement");
    o.max_evaluations=1;
    const auto limited=trust_newton(fg,h,{start},lo,hi,o);
    gate(limited.stop==TrustStop::evaluation_limit&&limited.evaluations==1&&
         limited.roundoff_polish_steps==0,"polishing must respect evaluation budget");
    std::cout<<"ROUNDOFF_POLISH projected="<<polished.projected_gradient
             <<" steps="<<polished.roundoff_polish_steps<<'\n';
}
void rosenbrock(){
    TrustValueGradient fg=[](const Vector& x,Vector& g){const double a=10*(x[1]-x[0]*x[0]),b=1-x[0];g={-20*x[0]*a-b,10*a};return .5*(a*a+b*b);};
    TrustHessianAction gn=[](const Vector& x,const Vector& d){const double j=-20*x[0]*d[0]+10*d[1];return Vector{-20*x[0]*j+d[0],10*j};};
    TrustOptions o;o.initial_radius=2.;o.cg_relative_tolerance=1e-10;o.max_iterations=500;o.max_evaluations=501;
    auto a=trust_newton(fg,gn,{-1.2,1.},{-2.,-1.},{2.,3.},o);
    gate(a.stop==TrustStop::stationary&&a.value<1e-14&&std::abs(a.x[0]-1.)<1e-6&&std::abs(a.x[1]-1.)<1e-6&&a.rejected>0,"nonlinear GN with trust rejection");
    std::cout<<"ROSENBROCK value="<<a.value<<" projected="<<a.projected_gradient<<" accepted="<<a.accepted<<" rejected="<<a.rejected<<" actions="<<a.actions<<'\n';
    rejects([&]{trust_newton(fg,gn,{-3.,0.},{-2.,-1.},{2.,3.},o);});
    rejects([&]{trust_newton(fg,[](const Vector&,const Vector&){return Vector{1.};},{0.,0.},{-2.,-1.},{2.,3.},o);});
    rejects([&]{trust_newton([](const Vector&,Vector& g){g[0]=1.;return 0.;},gn,{0.,0.},{-2.,-1.},{2.,3.},o);});
}
}
int main(){try{quadratic();negative_curvature();rosenbrock();roundoff_polishing();std::cout<<"TRUST_NEWTON PASS\n";}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
