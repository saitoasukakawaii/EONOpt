#include <eonopt/joint_least_squares.hpp>
#include <iomanip>
#include <iostream>

using namespace eonopt;
namespace {
void check(bool b,const char* why){if(!b)throw std::runtime_error(why);}
void near(double a,double b,double tol=1e-10){if(!std::isfinite(a)||std::abs(a-b)>tol)throw std::runtime_error("joint numerical mismatch");}
template<class F>void rejected(F f){bool ok=false;try{f();}catch(const std::invalid_argument&){ok=true;}check(ok,"invalid input accepted");}
void shared_and_local(){
    std::size_t train=0,hold=0;
    JointProblem p({"shared","local-a","local-b"},{
        {"a",ExperimentRole::training,{0,1},2,4.,[&](const Vector& x){++train;return ResidualBlock{{x[0]+x[1]-5.,x[0]-2.},{{1.,1.},{1.,0.}}};}},
        {"b",ExperimentRole::training,{2,0},1,1.,[&](const Vector& x){++train;return ResidualBlock{{x[0]+2*x[1]-3.},{{1.,2.}}};}},
        {"held",ExperimentRole::holdout,{0,1,2},1,1.,[&](const Vector& x){++hold;return ResidualBlock{{x[0]+x[1]+x[2]-4.},{{1.,1.,1.}}};}}
    });
    const auto lin=p.linearize({1.,1.,1.},ExperimentRole::training);
    check(lin.rows()==3&&lin.dimension()==3&&lin.costs().size()==2&&hold==0,"training layout");
    near(lin.value(),20.);check(lin.residual()==Vector({-6.,-2.,0.}),"weighted residual");
    check(lin.gradient()==Vector({-16.,-12.,0.}),"scatter gradient");
    const Vector v{.2,-.3,.4},w{-.1,.7,1.2};
    const auto a=lin.apply(v),b=lin.transpose(w),h=lin.gauss_newton(v);
    near(trust_detail::dot(a,w),trust_detail::dot(v,b));
    near(h[0],2.);near(h[1],-.4);near(h[2],.8);
    check(train==2,"actions invoked models");
    TrustOptions opts;opts.gradient_tolerance=1e-10;opts.cg_relative_tolerance=1e-3;
    const auto fit=fit_joint(p,{1.,1.,1.},{-5.,-5.,-5.},{5.,5.,5.},120,opts);
    check(fit.optimizer.stop==TrustStop::stationary,"joint stationarity");
    near(fit.optimizer.x[0],2.,1e-8);near(fit.optimizer.x[1],3.,1e-8);near(fit.optimizer.x[2],-1.,1e-8);
    near(fit.optimizer.value,0.,1e-18);check(hold==0&&train==2+fit.model_evaluations,"holdout leakage or budget");
    check(fit.model_evaluations<=120&&fit.training_costs.size()==2,"fit accounting");
    const auto held=p.linearize(fit.optimizer.x,ExperimentRole::holdout);
    near(held.value(),0.,1e-16);check(hold==1,"explicit holdout");
    std::cout<<"EOPT_JOINT recovered "<<fit.optimizer.x[0]<<' '<<fit.optimizer.x[1]<<' '<<fit.optimizer.x[2]
             <<" objective "<<fit.optimizer.value<<" projected_gradient "<<fit.optimizer.projected_gradient
             <<" model_evaluations "<<fit.model_evaluations<<'\n';
    const auto limited=fit_joint(p,{1.,1.,1.},{-5.,-5.,-5.},{5.,5.,5.},3,opts);
    check(limited.optimizer.stop==TrustStop::evaluation_limit&&limited.model_evaluations==2,"partial budget dispatched");
    rejected([&]{(void)fit_joint(p,{1.,1.,1.},{-5.,-5.,-5.},{5.,5.,5.},1,opts);});
}
void nonlinear_rejection(){
    std::size_t calls=0;
    JointProblem p({"x"},{{"nonlinear",ExperimentRole::training,{0},1,1.,[&](const Vector& x){
        ++calls;return ResidualBlock{{x[0]*x[0]-1.},{{2*x[0]}}};}}});
    TrustOptions o;o.initial_radius=10.;o.max_radius=10.;o.gradient_tolerance=1e-10;
    const auto fit=fit_joint(p,{.1},{0.},{10.},100,o);
    near(fit.optimizer.x[0],1.,1e-8);
    check(fit.optimizer.stop==TrustStop::stationary&&fit.optimizer.rejected>0&&calls==fit.model_evaluations,"rejected trial cache");
    std::cout<<"EOPT_JOINT nonlinear_rejections "<<fit.optimizer.rejected<<" calls "<<calls<<'\n';
}
void contracts(){
    const BlockModel f=[](const Vector&){return ResidualBlock{{0.},{{1.}}};};
    rejected([&]{JointProblem p({"x","x"},{{"a",ExperimentRole::training,{0},1,1.,f}});});
    rejected([&]{JointProblem p({"x","y"},{{"a",ExperimentRole::training,{0},1,1.,f}});});
    rejected([&]{JointProblem p({"x"},{{"a",ExperimentRole::training,{0,0},1,1.,f}});});
    rejected([&]{JointProblem p({"x"},{{"a",ExperimentRole::training,{0},1,0.,f}});});
    JointProblem p({"x"},{{"a",ExperimentRole::training,{0},2,1.,f}});
    rejected([&]{(void)p.linearize({0.},ExperimentRole::training);});
    rejected([&]{(void)p.linearize({0.},ExperimentRole::holdout);});
    JointProblem bad({"x"},{{"a",ExperimentRole::training,{0},1,1.,[](const Vector&)->ResidualBlock{throw std::runtime_error("native failed");}}});
    bool failed=false;try{(void)fit_joint(bad,{0.},{-1.},{1.},10);}catch(const std::runtime_error& e){failed=std::string(e.what())=="native failed";}
    check(failed,"model error swallowed");
}
}
int main(){std::cout<<std::setprecision(17);shared_and_local();nonlinear_rejection();contracts();}
