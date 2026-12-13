#include "eonopt/backends.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    using namespace eonopt;
    // Synthetic two-element Windkessel: steady pressure and pressure decay.
    // Units: mmHg, mL, s; R=mmHg*s/mL, C=mL/mmHg.
    const ParameterSpace space({{"R",0.2,3,Scale::logarithmic},{"C",0.3,5,Scale::logarithmic}});
    const Model predict=[](const Vector& p) {
        const double R=p[0], C=p[1];
        return Vector{80*R,100*std::exp(-0.3/(R*C)),100*std::exp(-0.9/(R*C)),100*std::exp(-1.5/(R*C))};
    };
    const Vector truth{1.2,1.8};
    const auto residual=weighted_residual(predict,predict(truth),Vector(4,1));
    const auto f=[&](const Vector& p){return least_squares_cost(residual(p));};
    const auto r=pattern_search(space,f,{0.6,3.5},{50000,0.25,1e-9});
    std::cout<<std::setprecision(12)<<"synthetic calibration: R="<<r.parameters[0]<<" C="<<r.parameters[1]
             <<" loss="<<r.objective<<" evaluations="<<r.evaluations<<" stop="<<to_string(r.stop)<<'\n';
    Evaluator e(space,scalar_model([&](const Vector& p){return predict(p)[2];}));
    SobolDesign design(space,20000,2026); const auto indices=sobol_jansen(design,evaluate_sobol(e,design));
    for(std::size_t i=0;i<space.size();++i) std::cout<<space.parameters()[i].name<<" S1="<<indices.first[i]<<" ST="<<indices.total[i]<<'\n';
    return r.stop==StopReason::converged?0:1;
}
