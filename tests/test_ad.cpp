#include "eonopt/autodiff.hpp"
#include <iostream>
using namespace eonopt;
int main(){
    auto f=[](const std::vector<Dual>& x){return std::vector<Dual>{x[0]*x[1]+exp(x[0]),sin(x[1])/x[0]+log(x[0])};};
    auto J=forward_jacobian(f,{2.,.3});
    auto near=[](double a,double b){ensure(std::abs(a-b)<1e-12,"AD mismatch");};
    near(J[0][0],.3+std::exp(2.));near(J[0][1],2.);
    near(J[1][0],-.25*std::sin(.3)+.5);near(J[1][1],.5*std::cos(.3));
    std::cout<<"Forward AD analytic Jacobian PASS\n";
}
