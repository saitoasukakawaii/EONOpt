#pragma once
#include "eonopt/advanced.hpp"
#ifdef EONOPT_HAS_SACADO
#include <Sacado_Fad_DFad.hpp>
#include <climits>
namespace eonopt {
using SacadoDual=Sacado::Fad::DFad<double>;
// One vector-forward evaluation; use for small/moderate independent parameter sets.
template<class F> Matrix sacado_jacobian(F&& f,const Vector& x){
    ensure(!x.empty()&&x.size()<=INT_MAX,"invalid Sacado dimension");require_finite(x);
    std::vector<SacadoDual> seeded;for(std::size_t j=0;j<x.size();++j)seeded.emplace_back(static_cast<int>(x.size()),static_cast<int>(j),x[j]);
    auto y=f(seeded);ensure(!y.empty(),"empty Sacado response");
    Matrix j(y.size(),Vector(x.size()));
    for(std::size_t i=0;i<y.size();++i){ensure(y[i].size()==0||y[i].size()==static_cast<int>(x.size()),"Sacado derivative dimension");
        require_finite({y[i].val()});for(std::size_t k=0;k<x.size();++k)j[i][k]=y[i].size()==0?0.:y[i].dx(static_cast<int>(k));require_finite(j[i]);}
    return j;
}
}
#endif
