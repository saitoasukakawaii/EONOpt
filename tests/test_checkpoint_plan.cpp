#include "eonopt/checkpoint_plan.hpp"
#include <iostream>
using namespace eonopt;
int main(){
    auto p=plan_checkpoints(24,3),naive=plan_checkpoints(24,0);
    ensure(p.advance_calls<naive.advance_calls&&naive.advance_calls==300,"checkpoint planning cost");
    std::size_t expected=24;double lambda=0,gradient=0;const double a=.8,parameter=.3;
    auto advance=[&](std::size_t k,const Vector& u){return Vector{a*u[0]+parameter*.02*k};};
    auto stats=execute_checkpoint_plan(p,{parameter},advance,[&](std::size_t k,const Vector& prev,const Vector& cur){
        ensure(k==expected--&&std::abs(cur[0]-advance(k,prev)[0])<1e-13,"reverse order/state");
        lambda+=cur[0];gradient+=lambda*.02*k;lambda*=a;
    });
    gradient+=lambda+parameter;
    auto objective=[&](double x){double u=x,J=.5*u*u;for(int k=1;k<=24;++k){u=a*u+x*.02*k;J+=.5*u*u;}return J;};
    ensure(std::abs(gradient-(objective(parameter+1e-6)-objective(parameter-1e-6))/2e-6)<1e-8&&stats.peak_extra_checkpoints<=3,"scheduled checkpoint gradient");
    std::cout<<"Checkpoint advances "<<stats.advances<<" vs "<<naive.advance_calls<<", peak saved "<<stats.peak_extra_checkpoints<<"\n";
}
