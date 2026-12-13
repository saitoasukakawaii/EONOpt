#include <eonopt/hpc_backends.hpp>
#include <cmath>
#include <iostream>
#ifdef EONOPT_HAS_PETSC
#error "Serial Ipopt target leaked MPI backend definitions"
#endif
int main(){
    eonopt::ParameterSpace s({{"a",0,1},{"b",0,1}});
    auto r=eonopt::optimize_ipopt(s,[](const eonopt::Vector& p){
        return std::make_pair(eonopt::Vector{p[0]*p[0]+p[1]*p[1],p[0]+p[1]},eonopt::Matrix{{2*p[0],2*p[1]},{1,1}});
    },{.2,.3},{1},{1});
    if(r.optimization.stop!=eonopt::StopReason::converged||r.max_violation>1e-7||std::abs(r.optimization.parameters[0]-.5)>1e-5)return 1;
    std::cout<<"Installed isolated Ipopt PASS\n";
}
