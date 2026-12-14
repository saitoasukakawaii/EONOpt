#include "eonopt/backends.hpp"
#include <openturns/JansenSensitivityAlgorithm.hxx>
#include <openturns/Sample.hxx>
#include <cmath>

namespace eonopt {
SobolResult sobol_openturns(const SobolDesign& d,const Vector& y) {
    // The native design has OpenTURNS' required A, B, A_B^i block order.
    // Native validation also rejects degenerate variance and invalid observations.
    auto result=sobol_jansen(d,y);
    OT::Sample input(d.size(),d.dimension()),output(d.size(),1);
    for(std::size_t i=0;i<d.size();++i) {
        const auto x=d.point(i);
        for(std::size_t j=0;j<d.dimension();++j) input(i,j)=x[j];
        output(i,0)=y[i];
    }
    OT::JansenSensitivityAlgorithm algorithm(input,output,d.base_size());
    const auto first=algorithm.getFirstOrderIndices(),total=algorithm.getTotalOrderIndices();
    for(std::size_t j=0;j<d.dimension();++j) {
        result.first[j]=first[j]; result.total[j]=total[j];
        if(!std::isfinite(result.first[j])||!std::isfinite(result.total[j])) throw std::domain_error("nonfinite OpenTURNS sensitivity");
    }
    return result;
}
} // namespace eonopt
