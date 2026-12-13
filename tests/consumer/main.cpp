#include <eonopt/core.hpp>
#include <eonopt/inference.hpp>
#include <eonopt/parallel_pareto.hpp>
#include <eonopt/sacado_sensitivity.hpp>
#include <eonopt/sundials_sensitivity.hpp>
#include <eonopt/distributed_checkpoint.hpp>
#include <iostream>
int main(){
    eonopt::ParameterSpace s({{"x",0,1}});
    auto r=eonopt::pattern_search(s,[](const eonopt::Vector& x){return (x[0]-.4)*(x[0]-.4);},{.8});
    eonopt::ensure(std::abs(r.parameters[0]-.4)<1e-5,"installed optimizer");
#ifdef EONOPT_HAS_SACADO
    auto j=eonopt::sacado_jacobian([](const std::vector<eonopt::SacadoDual>& x){return std::vector<eonopt::SacadoDual>{x[0]*x[0]};},{.4});
    eonopt::ensure(std::abs(j[0][0]-.8)<1e-12,"installed Sacado");
#endif
#ifdef EONOPT_HAS_SUNDIALS
    auto y=eonopt::cvodes_forward([](double,const eonopt::Vector& u,const eonopt::Vector& p){return eonopt::Vector{-p[0]*u[0]};},
        [](double,const eonopt::Vector& u,const eonopt::Vector& p){return std::make_pair(eonopt::Matrix{{-p[0]}},eonopt::Matrix{{-u[0]}});},{1},{.3},{{0}},0,1);
    eonopt::ensure(std::abs(y.state[0]-std::exp(-.3))<1e-7,"installed CVODES");
#endif
    std::cout<<"Installed consumer PASS\n";
}
