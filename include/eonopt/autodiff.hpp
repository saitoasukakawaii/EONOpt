#pragma once
#include "eonopt/advanced.hpp"

namespace eonopt {
// Scalar forward directional dual number. Use unqualified math calls with ADL.
// No implicit conversion to double: derivative loss is a compile-time error.
struct Dual {
    double value, tangent;
    Dual(double v=0,double t=0):value(v),tangent(t){}
};
inline Dual operator+(Dual a,Dual b){return {a.value+b.value,a.tangent+b.tangent};}
inline Dual operator-(Dual a,Dual b){return {a.value-b.value,a.tangent-b.tangent};}
inline Dual operator-(Dual a){return {-a.value,-a.tangent};}
inline Dual operator*(Dual a,Dual b){return {a.value*b.value,a.tangent*b.value+a.value*b.tangent};}
inline Dual operator/(Dual a,Dual b){return {a.value/b.value,(a.tangent-a.value/b.value*b.tangent)/b.value};}
inline Dual exp(Dual a){double v=std::exp(a.value);return {v,v*a.tangent};}
inline Dual log(Dual a){return {std::log(a.value),a.tangent/a.value};}
inline Dual sin(Dual a){return {std::sin(a.value),std::cos(a.value)*a.tangent};}
inline Dual cos(Dual a){return {std::cos(a.value),-std::sin(a.value)*a.tangent};}
inline Dual sqrt(Dual a){double v=std::sqrt(a.value);return {v,a.tangent/(2*v)};}
inline Dual pow(Dual a,double b){return {std::pow(a.value,b),b==0?0:b*std::pow(a.value,b-1)*a.tangent};}
// One seeded directional model call per input. Model must be smooth and deterministic.
template<class F> Matrix forward_jacobian(F&& f,const Vector& x){
    ensure(!x.empty(),"empty AD point");require_finite(x);Matrix J;Vector primal;
    for(std::size_t j=0;j<x.size();++j){
        std::vector<Dual> a;for(std::size_t k=0;k<x.size();++k)a.emplace_back(x[k],k==j?1.:0.);
        auto y=f(a);ensure(!y.empty(),"empty AD output");
        if(j==0){J=Matrix(y.size(),Vector(x.size()));primal.resize(y.size());}
        ensure(y.size()==J.size(),"AD output dimension changed");
        for(std::size_t i=0;i<y.size();++i){require_finite({y[i].value,y[i].tangent});if(j==0)primal[i]=y[i].value;else ensure(y[i].value==primal[i],"AD model primal changed across seeds");J[i][j]=y[i].tangent;}
    }
    return J;
}
} // namespace eonopt
