#include <eonopt/physical_prior_joint.hpp>
#include <iostream>
using namespace eonopt;
namespace {
void gate(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
void near(double a,double b,double tol,const char* what){gate(std::isfinite(a)&&std::abs(a-b)<=tol,what);}
}
int main(){
    std::size_t calls=0,held=0;
    ParameterSpace space({{"a",.5,8.,Scale::logarithmic},{"b",-3.,4.}});
    const ScaledJointProblem problem(space,{
        {"train",ExperimentRole::training,{0,1},2,1.,[&](const Vector& x){
            ++calls;return ResidualBlock{{2.*(x[0]-4.),x[1]-1.},{{2.,0.},{0.,1.}}};}},
        {"held",ExperimentRole::holdout,{0,1},1,1.,[&](const Vector& x){
            ++held;return ResidualBlock{{x[0]+x[1]-4.},{{1.,1.}}};}}
    });
    PhysicalPriors prior{PhysicalGaussianPrior{2.,1.},PhysicalGaussianPrior{-1.,2.}};
    const Vector initial{1.,0.};
    const auto z=space.normalize(initial);
    const auto rows=physical_prior_rows(space,prior,z);
    for(std::size_t j=0;j<z.size();++j){
        auto lo=z,hi=z;lo[j]-=1e-5;hi[j]+=1e-5;
        const auto a=physical_prior_rows(space,prior,lo),b=physical_prior_rows(space,prior,hi);
        near((b.residual[j]-a.residual[j])/2e-5,rows.diagonal[j],1e-8,"prior chain rule");
    }
    TrustOptions options;options.gradient_tolerance=1e-8;options.cg_relative_tolerance=1e-3;
    const auto fit=fit_physical_map(problem,initial,prior,100,options);
    gate(fit.training.fit.optimizer.stop==TrustStop::stationary,"MAP stationarity");
    near(fit.training.physical[0],3.6,1e-7,"analytic log physical MAP");
    near(fit.training.physical[1],.6,1e-7,"analytic linear physical MAP");
    gate(calls==fit.training.fit.model_evaluations&&calls<=100&&held==0,"prior or UQ dispatched model");
    gate(fit.information.data_rank.rank==2&&fit.information.augmented_rank.rank==2&&
         fit.information.status==CovarianceStatus::available,"MAP rank/covariance");
    near(fit.information.physical_covariance[0][0],.2,1e-10,"physical covariance a");
    near(fit.information.physical_covariance[1][1],.8,1e-10,"physical covariance b");
    near(fit.information.physical_covariance[1][0],0.,1e-10,"covariance off diagonal");
    auto bad=prior;bad[0]->sd=0.;
    const auto before=calls;
    bool rejected=false;
    try{(void)fit_physical_map(problem,initial,bad,100,options);}catch(const std::invalid_argument&){rejected=true;}
    gate(rejected&&calls==before,"invalid prior dispatched model");
    options.max_evaluations=1;
    const auto limited=fit_physical_map(problem,initial,prior,1,options);
    gate(limited.training.fit.optimizer.stop!=TrustStop::stationary&&
         limited.information.physical_covariance.empty()&&held==0,"nonstationary covariance withheld");
    std::cout<<"PHYSICAL_MAP analytic linear/log MAP, physical covariance, callback accounting PASS\n";
}
