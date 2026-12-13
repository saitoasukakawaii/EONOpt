#include "eonopt/sacado_sensitivity.hpp"
#include "eonopt/sundials_sensitivity.hpp"
#include <iostream>
using namespace eonopt;
int main(){
#ifdef EONOPT_HAS_SACADO
    auto j=sacado_jacobian([](const std::vector<SacadoDual>& x){using std::exp;return std::vector<SacadoDual>{x[0]*x[1]+exp(x[0]),SacadoDual(3.)};},{.4,.7});
    ensure(std::abs(j[0][0]-.7-std::exp(.4))<1e-12&&std::abs(j[0][1]-.4)<1e-12&&j[1][0]==0&&j[1][1]==0,"Sacado regression");
    std::cout<<"Sacado vector AD PASS\n";
#endif
#ifdef EONOPT_HAS_SUNDIALS
    const double p=.7,q=1.2,t=2.;
    auto r=cvodes_forward([](double,const Vector& y,const Vector& p){return Vector{-p[0]*y[0]};},
        [](double,const Vector& y,const Vector& p){return std::make_pair(Matrix{{-p[0]}},Matrix{{-y[0],0}});},
        {q},{p,q},{{0,1}},0,t);
    const double e=std::exp(-p*t);
    ensure(std::abs(r.state[0]-q*e)<2e-7&&std::abs(r.sensitivity[0][0]+t*q*e)<2e-7&&std::abs(r.sensitivity[0][1]-e)<2e-7,"CVODES state/sensitivity regression");
    std::cout<<"CVODES forward sensitivity PASS\n";
#endif
}
