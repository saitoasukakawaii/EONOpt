#include <eonopt/physical_unit_map.hpp>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void gate(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class F> void rejects(F f){
    bool caught=false;try{f();}catch(const std::invalid_argument&){caught=true;}
    gate(caught,"expected invalid unit map rejection");
}
}
int main(){
    using eonopt::PhysicalUnitMap;
    const double r=133.322/1e-6,p=1000./133.322;
    PhysicalUnitMap map({1./r,p});
    const std::vector<double> global{2.*r,9./p};
    const auto x=map.local_values(global);
    gate(std::abs(x[0]-2.)<1e-14&&std::abs(x[1]-9.)<1e-14,"mixed unit value conversion");
    const auto residual=[](const std::vector<double>& y){return y[0]*y[1]+y[0]*y[0];};
    const auto jac=map.pullback({{x[1]+2.*x[0],x[0]}});
    for(std::size_t j=0;j<global.size();++j){
        auto lo=global,hi=global;
        const double h=global[j]*1e-5;lo[j]-=h;hi[j]+=h;
        const double fd=(residual(map.local_values(hi))-residual(map.local_values(lo)))/(2.*h);
        gate(std::abs(fd-jac[0][j])<1e-8*std::abs(jac[0][j]),"physical Jacobian chain rule");
    }
    gate(map.pullback({{0.,-2.}})[0][0]==0.,"zero derivative preserved");
    const double max=std::numeric_limits<double>::max(),tiny=std::numeric_limits<double>::min();
    rejects([]{PhysicalUnitMap bad({});});
    rejects([]{PhysicalUnitMap bad({0.});});
    rejects([]{PhysicalUnitMap bad({-1.});});
    rejects([&]{PhysicalUnitMap bad({std::numeric_limits<double>::infinity()});});
    rejects([&]{(void)map.local_values({1.});});
    rejects([&]{(void)map.pullback({{1.}});});
    rejects([&]{(void)PhysicalUnitMap({2.}).local_values({max});});
    rejects([&]{(void)PhysicalUnitMap({tiny}).pullback({{tiny}});});
    rejects([&]{(void)map.local_values({std::numeric_limits<double>::quiet_NaN(),1.});});
    std::cout<<"PHYSICAL_UNIT_MAP mixed units, finite differences, zero, shape, overflow/underflow PASS\n";
}
