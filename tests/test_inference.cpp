#include "eonopt/inference.hpp"
#include <iostream>
using namespace eonopt;
int main(){
    GaussianProcess gp({{0},{.5},{1}},{1,0,1},{.25},1,1e-10);
    ensure(std::abs(gp.predict({.5}).mean)<1e-8,"GP interpolation");
    ensure(gp.predict({.25}).variance>gp.predict({.5}).variance,"GP variance");
    ensure(select_ei(gp,{{.5},{.35},{.95}},0)==1,"EI selection");
    ensure(std::abs(expected_improvement({.3,0},.5)-.2)<1e-12,"deterministic EI");
    Matrix pool;for(int i=0;i<=40;++i)pool.push_back({i/40.});
    auto adaptive=adaptive_gp_search([](const Vector& x){return (x[0]-.325)*(x[0]-.325);},{{0},{.5},{1}},pool,{.25},10,1,1e-9);
    ensure(adaptive.evaluations==10&&adaptive.points.size()==10&&std::abs(adaptive.points[adaptive.best_index][0]-.325)<=.05,"adaptive GP optimum");
    auto chain=metropolis([](const Vector& x){double z=(x[0]-.45)/.08;return -.5*z*z;},{.45},{.07},30000,3000,42);
    Vector samples;for(const auto& x:chain.samples)samples.push_back(x[0]);
    auto m=summarize(samples);
    ensure(std::abs(m.mean-.45)<.008&&std::abs(m.variance-.0064)<.0008,"MCMC Gaussian moments");
    ensure(chain.accepted>chain.proposed/5&&chain.accepted<chain.proposed,"MCMC acceptance");
    std::vector<Chain> chains;
    for(int i=0;i<3;++i)chains.push_back(metropolis([](const Vector& x){double z=(x[0]-.45)/.08;return -.5*z*z;},{.2+.2*i},{.07},6000,2000,100+i));
    auto diagnostics=diagnose_chains(chains,300);
    ensure(diagnostics.split_rhat[0]<1.05&&diagnostics.approximate_ess[0]>200,"MCMC chain diagnostics");
    ParameterSpace p({{"x",1,10,Scale::logarithmic}});
    ensure(std::abs(unit_log_jacobian(p,{0})-std::log(std::log(10.)))<1e-12,"log coordinate Jacobian");
    auto f=fisher_information({{1,2},{2,4}},{1,1});
    auto id=identify(f);ensure(id.rank==1&&std::isinf(id.condition)&&std::abs(id.eigenvalues[0]-25)<1e-10,"rank-deficient Fisher");
    auto full=identify(fisher_information({{1,0},{0,2}},{1,1}));
    ensure(full.rank==2&&std::abs(full.condition-4)<1e-10,"full rank Fisher");
    for(std::size_t i=0;i<2;++i){double a=0;for(std::size_t j=0;j<2;++j)a+=f[i][j]*id.eigenvectors[j][0];ensure(std::abs(a-id.eigenvalues[0]*id.eigenvectors[i][0])<1e-10,"Fisher eigenvector");}
    std::cout<<"GP / EI, Bayesian Gaussian posterior, Fisher eigenanalysis PASS\n";
}
