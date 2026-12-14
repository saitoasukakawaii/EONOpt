#include <eonopt/scaled_joint.hpp>
#include <iomanip>
#include <iostream>
using namespace eonopt;
namespace {
void gate(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
void near(double a,double b,double tolerance,const char* what){
    if(!std::isfinite(a)||std::abs(a-b)>tolerance)throw std::runtime_error(what);
}
}
int main(){
    std::size_t train=0,hold=0;
    ParameterSpace space({{"R",.5,8.,Scale::logarithmic},{"a",0.,8.},{"b",-3.,3.}});
    ScaledJointProblem p(space,{
        {"a",ExperimentRole::training,{0,1},2,4.,[&](const Vector& x){
            ++train;return ResidualBlock{{x[0]+x[1]-5.,x[0]-2.},{{1.,1.},{1.,0.}}};}},
        {"b",ExperimentRole::training,{2,0},1,1.,[&](const Vector& x){
            ++train;return ResidualBlock{{x[0]+2*x[1]-3.},{{1.,2.}}};}},
        {"held",ExperimentRole::holdout,{0,1,2},1,1.,[&](const Vector& x){
            ++hold;return ResidualBlock{{x[0]+x[1]+x[2]-4.},{{1.,1.,1.}}};}}
    });
    const Vector x{1.,1.,1.};
    const auto z=space.normalize(x);const auto lin=p.linearize_physical(x,ExperimentRole::training);
    near(lin.value(),20.,1e-12,"physical objective");
    const auto gradient=lin.gradient();
    near(gradient[0],-16.*std::log(16.),1e-11,"log gradient");
    near(gradient[1],-96.,1e-11,"linear gradient");
    near(gradient[2],0.,1e-11,"reordered column");
    double error=0.;
    for(std::size_t j=0;j<z.size();++j){
        auto lo=z,hi=z;lo[j]-=1e-5;hi[j]+=1e-5;
        const auto a=p.unit_problem().linearize(lo,ExperimentRole::training).residual();
        const auto b=p.unit_problem().linearize(hi,ExperimentRole::training).residual();
        Vector v(z.size());v[j]=1.;const auto exact=lin.apply(v);
        for(std::size_t i=0;i<a.size();++i){
            const double fd=(b[i]-a[i])/2e-5;
            error=std::max(error,std::abs(fd-exact[i])/(1+std::abs(fd)));
        }
    }
    gate(error<1e-8,"unit Jacobian FD");
    const auto before=train;
    TrustOptions control;control.gradient_tolerance=1e-9;control.cg_relative_tolerance=1e-3;
    const auto fit=fit_scaled_joint(p,x,120,control);
    gate(fit.fit.optimizer.stop==TrustStop::stationary&&hold==0,"stationarity or holdout leakage");
    gate(train-before==fit.fit.model_evaluations&&fit.fit.model_evaluations<=120,"model budget");
    const Vector expected{2.,3.,-1.};
    for(std::size_t i=0;i<expected.size();++i)near(fit.physical[i],expected[i],1e-8,"physical recovery");
    const auto held=p.linearize_physical(fit.physical,ExperimentRole::holdout);
    near(held.value(),0.,1e-16,"heldout objective");gate(hold==1,"holdout count");
    bool rejected=false;try{(void)p.linearize_physical({0.,1.,1.},ExperimentRole::training);}
    catch(const std::invalid_argument&){rejected=true;}gate(rejected,"invalid physical point");
    rejected=false;
    try{ScaledJointProblem bad(space,{{"bad",ExperimentRole::training,{0,0},1,1.,
        [](const Vector&){return ResidualBlock{{0.},{{1.,1.}}};}}});}
    catch(const std::invalid_argument&){rejected=true;}gate(rejected,"duplicate local binding");
    std::cout<<std::setprecision(17)<<"SCALED_JOINT physical "<<fit.physical[0]<<' '<<fit.physical[1]<<' '<<fit.physical[2]
             <<" objective "<<fit.fit.optimizer.value<<" gradient "<<fit.fit.optimizer.projected_gradient
             <<" fd_error "<<error<<" calls "<<fit.fit.model_evaluations<<" holdout "<<held.value()<<'\n';
}
