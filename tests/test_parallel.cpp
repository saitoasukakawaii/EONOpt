#include "eonopt/parallel_pareto.hpp"
#include <iostream>
using namespace eonopt;
int main(){
    ParameterSpace space({{"x",0,1},{"y",0,1}});
    auto result=parallel_pareto(space,[](std::size_t){return Model([](const Vector& x){return Vector{x[0]*x[0]+x[1]*x[1],(1-x[0])*(1-x[0])+x[1]*x[1]};});},2,4,600,80,19);
    ensure(result.evaluations==2400&&result.parameters.size()<=80&&result.parameters.size()>10,"parallel budget or archive");
    ensure(pareto_front(result.objectives).size()==result.objectives.size(),"dominated archive");
    double lo=1,hi=0;for(std::size_t i=0;i<result.parameters.size();++i){auto x=result.parameters[i];lo=std::min(lo,x[0]);hi=std::max(hi,x[0]);ensure(std::abs(result.objectives[i][0]-dot(x,x))<1e-12,"objective mismatch");}
    ensure(lo<.1&&hi>.9,"Pareto coverage");
    std::cout<<"Asynchronous Pareto archive PASS\n";
}
