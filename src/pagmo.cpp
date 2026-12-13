#include "eonopt/hpc_backends.hpp"
#include <pagmo/algorithms/nsga2.hpp>
#include <pagmo/population.hpp>
#include <pagmo/problem.hpp>
#include <memory>

namespace eonopt {
namespace {
struct UDP {
    std::shared_ptr<Evaluator> evaluator;
    std::size_t n=1,m=2;
    pagmo::vector_double fitness(const pagmo::vector_double& x) const {
        if(!evaluator)throw std::logic_error("uninitialized problem");
        auto y=evaluator->evaluate(x);ensure(y.size()==m,"pagmo objective dimension");return y;
    }
    std::pair<pagmo::vector_double,pagmo::vector_double> get_bounds()const{return {Vector(n,0),Vector(n,1)};}
    pagmo::vector_double::size_type get_nobj()const{return m;}
};
}
ParetoResult optimize_nsga2(const ParameterSpace& s,const Model& f,std::size_t m,unsigned population,unsigned generations,unsigned seed,std::size_t budget) {
    ensure(m>=2&&population>=8&&population%4==0&&generations>0&&budget/population>generations,"invalid NSGA-II configuration or budget");
    auto e=std::make_shared<Evaluator>(s,f,budget);
    pagmo::population pop{UDP{e,s.size(),m},population,seed};
    pop=pagmo::nsga2(generations,.9,10.,1.0/s.size(),20.,seed).evolve(std::move(pop));
    const auto& y=pop.get_f();const auto& x=pop.get_x();
    ParetoResult result{{},{},e->calls()};
    for(auto i:pareto_front(y)){result.parameters.push_back(s.denormalize(x[i]));result.objectives.push_back(y[i]);}
    return result;
}
} // namespace eonopt
