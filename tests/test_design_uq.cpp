#include "eonopt/design_uq.hpp"
#include "eonopt/trust_newton.hpp"
#include <iostream>
using namespace eonopt;
namespace {
void gate(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void near(double x,double y,double tol=1e-11){gate(std::abs(x-y)<=tol*std::max(1.,std::abs(y)),"analytic mismatch");}
template<class F>void rejects(F f){bool yes=false;try{f();}catch(const std::exception&){yes=true;}gate(yes,"expected rejection");}
void covariance(){
    const Model H=[](const Vector& x){return Vector{4*x[0]+x[1],x[0]+3*x[1]};};
    auto c=functional_covariance(H,{{1.,0.},{0.,1.},{2.,-1.},{0.,0.}});
    const Matrix exact{{3./11,-1./11,7./11,0.},{-1./11,4./11,-6./11,0.},{7./11,-6./11,20./11,0.},{0.,0.,0.,0.}};
    for(std::size_t i=0;i<4;++i)for(std::size_t j=0;j<4;++j)near(c.covariance[i][j],exact[i][j]);
    gate(c.actions==9&&c.max_residual<1e-10,"covariance accounting");
    PrecisionOptions short_run;short_run.max_iterations=1;
    rejects([&]{functional_covariance(H,{{1.,0.}},short_run);});
    std::cout<<"COVARIANCE variance="<<c.covariance[2][2]<<" symmetry="<<c.max_symmetry_error<<" actions="<<c.actions<<'\n';
}
void design(){
    Model prior=[](const Vector& x){return Vector{x[0],x[1]};};
    // Duplicate highly informative direction should lose its initial rank
    // after a sensor is chosen. A second orthogonal sensor wins both criteria.
    std::vector<ScalarSensor> s{{{2.,0.},1.},{{2.,0.},1.},{{0.,1.},1.}};
    auto d=greedy_sensor_design(prior,s,2,DesignCriterion::d_optimal,100);
    auto a=greedy_sensor_design(prior,s,2,DesignCriterion::a_optimal,100);
    // D second gain for the duplicate is log(1.8), less than log(2).
    gate(d.selected==std::vector<std::size_t>({0,2})&&a.selected==d.selected,"updated sensor ranking");
    near(d.marginal_gain[0],std::log(5.));near(d.marginal_gain[1],std::log(2.));
    near(a.marginal_gain[0],.8);near(a.marginal_gain[1],.5);
    gate(d.solves==5&&d.actions==10&&a.actions==10,"sensor accounting");
    auto b=greedy_sensor_design(prior,s,2,DesignCriterion::d_optimal,5);
    gate(b.budget_exhausted&&b.selected.empty()&&b.actions==5,"partial round budget gate");
    auto z=greedy_sensor_design(prior,{{{0.,0.},1.}},1,DesignCriterion::a_optimal,10);
    gate(z.selected.empty()&&!z.budget_exhausted,"zero information sensor");
    rejects([&]{greedy_sensor_design(prior,{{{1.,0.},0.}},1,DesignCriterion::a_optimal,10);});
    std::cout<<"DESIGN D="<<d.marginal_gain[0]+d.marginal_gain[1]<<" A="<<a.marginal_gain[0]+a.marginal_gain[1]<<" actions="<<d.actions<<'\n';
}
void gaussian(){
    // R=[[2,.5],[.5,1]], B=[1,2]^T -> C=[[3,2.5],[2.5,5]].
    CorrelatedGaussian g({{2.,.5},{.5,1.}},{{1.},{2.}},{.25,-.5});
    const Vector v{1.,-2.};auto p=g.precision(v);auto w=g.whiten(v);
    near(p[0],10./8.75);near(p[1],-8.5/8.75);near(g.log_determinant(),std::log(8.75));
    const double q=(10.+17.)/8.75;near(precision_detail::inner(w,w),q);
    near(g.negative_log_likelihood({.75,-1.5},{0.,0.}),.5*(q+std::log(8.75)+2*std::log(2*std::acos(-1.))));
    rejects([]{CorrelatedGaussian invalid({{1.,.2},{.3,1.}});});
    rejects([]{CorrelatedGaussian invalid({{-1.,0.},{0.,1.}},{{2.},{0.}});});
    rejects([]{CorrelatedGaussian invalid({{1.,0.},{0.,1.}},{{1.,2.},{1.}});});
    std::cout<<"GAUSSIAN quadratic="<<q<<" logdet="<<g.log_determinant()<<'\n';
}
void fidelity(){
    const Matrix pool{{0.},{.25},{.5},{.75},{1.}};
    std::array<std::size_t,3> calls{};
    std::array<ScalarModel,3> model;
    for(std::size_t l=0;l<3;++l)model[l]=[&,l](const Vector& x){++calls[l];double r=x[0]-(l==0?.4:l==1?.65:.78);return r*r+double(2-l);};
    auto r=three_level_screen(model,pool,{5,3,2},{1.,4.,20.},57.);
    gate(calls==std::array<std::size_t,3>({5,3,2})&&r.best_high==3&&r.declared_cost==57.,"three-level screening");
    for(std::size_t i=0;i<r.indices[2].size();++i){double x=pool[r.indices[2][i]][0]-.78;near(r.values[2][i],x*x);}
    auto refined=trust_newton([](const Vector& x,Vector& g){double d=x[0]-.78;g={2*d};return d*d;},
        [](const Vector&,const Vector& d){return Vector{2*d[0]};},pool[r.best_high],{0.},{1.});
    gate(refined.stop==TrustStop::stationary&&std::abs(refined.x[0]-.78)<1e-10,"high-fidelity Newton refinement");
    const auto before=calls;
    rejects([&]{three_level_screen(model,pool,{5,3,2},{1.,4.,20.},56.);});
    rejects([&]{three_level_screen(model,{{0.},{0.}},{2,1,1},{1.,4.,20.},100.);});
    gate(calls==before,"validation must precede expensive callbacks");
    std::cout<<"FIDELITY low/mid/high="<<calls[0]<<'/'<<calls[1]<<'/'<<calls[2]<<" best="<<pool[r.best_high][0]<<" refined="<<refined.x[0]<<" cost="<<r.declared_cost<<'\n';
}
}
int main(){try{covariance();design();gaussian();fidelity();std::cout<<"DESIGN_UQ PASS\n";}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
