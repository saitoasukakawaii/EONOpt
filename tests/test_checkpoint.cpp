#include "eonopt/checkpoint.hpp"
#include <iostream>
using namespace eonopt;
int main(){
    const double p=.7,a=.82;const std::size_t n=21;
    auto advance=[&](std::size_t k,const Vector& u){return Vector{a*u[0]+p*.01*k};};
    auto linearize=[&](std::size_t k,const Vector&,const Vector& u){
        return TransientStep{{{-a}},{{-.01*k}},{u[0]},{0},[](const Vector& x){return x;},[](const Vector& x){return x;}};
    };
    InitialSensitivity initial{{{1}},{p},{0}};
    auto cp=record_checkpoints({p},n,5,advance);
    std::vector<TransientStep> steps;Vector u{p};for(std::size_t k=1;k<=n;++k){auto v=advance(k,u);steps.push_back(linearize(k,u,v));u=v;}
    auto full=transient_adjoint_gradient(initial,steps);
    auto result=replay_adjoint(initial,cp,advance,linearize);
    ensure(std::abs(result.gradient[0]-full[0])<1e-12&&result.recomputed_steps==n&&result.peak_segment_states<=6,"checkpoint replay mismatch");
    auto objective=[&](double x){double z=x,J=.5*z*z;for(std::size_t k=1;k<=n;++k){z=a*z+.01*k*x;J+=.5*z*z;}return J;};
    ensure(std::abs(result.gradient[0]-(objective(p+1e-6)-objective(p-1e-6))/2e-6)<1e-8,"checkpoint independent difference");
    cp.back().state[0]+=1;bool rejected=false;try{replay_adjoint(initial,cp,advance,linearize);}catch(const std::invalid_argument&){rejected=true;}
    ensure(rejected,"diverged replay accepted");std::cout<<"Checkpoint segment adjoint PASS\n";
}
