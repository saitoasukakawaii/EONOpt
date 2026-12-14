#include "eonopt/transient.hpp"
#include <iostream>
using namespace eonopt;
namespace {
// Backward Euler for a two-state, non-symmetric linear evolution, with a
// parameter-dependent initial condition, explicit objective and forcing.
constexpr double dt=.1;
constexpr int count=12;
Vector solve(const Vector& b){return {(b[0]+.2*b[1]/1.3)/1.1,b[1]/1.3};}
Vector transpose(const Vector& b){return {b[0]/1.1,(b[1]+.2*b[0]/1.1)/1.3};}
struct Trajectory { double J; InitialSensitivity initial; std::vector<TransientStep> steps; };
Trajectory simulate(const Vector& p) {
    Vector u{p[0]*p[0],p[1]};
    Trajectory out{.15*dot(u,u),{{{2*p[0],0},{0,1}},{.3*u[0],.3*u[1]},{0,0}},{}};
    for(int k=1;k<=count;++k){
        // R = A u - u_prev - dt (p0*p1, sin(p1)).
        const Vector rhs{u[0]+dt*p[0]*p[1],u[1]+dt*std::sin(p[1])};
        u=solve(rhs);
        const double w=(k==count?1.:dt);
        out.J+=.5*w*((u[0]-.4)*(u[0]-.4)+(u[1]+.2)*(u[1]+.2))+.01*dt*dot(p,p);
        out.steps.push_back({{{-1,0},{0,-1}},{{-dt*p[1],-dt*p[0]},{0,-dt*std::cos(p[1])}},
          {w*(u[0]-.4),w*(u[1]+.2)},{.02*dt*p[0],.02*dt*p[1]},solve,transpose});
    }
    return out;
}
}
int main(){
    Vector p{.7,.3};
    auto trajectory=simulate(p);
    auto a=transient_adjoint_gradient(trajectory.initial,trajectory.steps);
    auto t=transient_tangent_gradient(trajectory.initial,trajectory.steps);
    for(std::size_t j=0;j<p.size();++j){
        auto plus=p,minus=p;const double h=1e-6;plus[j]+=h;minus[j]-=h;
        double fd=(simulate(plus).J-simulate(minus).J)/(2*h);
        ensure(std::abs(a[j]-t[j])<1e-12,"transient tangent/adjoint disagreement");
        ensure(std::abs(a[j]-fd)<1e-8,"transient finite difference disagreement");
        std::cout<<"gradient["<<j<<"] adjoint="<<a[j]<<" tangent="<<t[j]<<" independent_fd="<<fd<<'\n';
    }
    auto rows=taylor_test([](const Vector& x){return simulate(x).J;},p,a,{.4,-.2},{.02,.01,.005,.0025});
    for(std::size_t i=1;i<rows.size();++i){
        double ratio=rows[i-1].first_order/rows[i].first_order;
        ensure(ratio>3.8&&ratio<4.2,"transient Taylor residual not quadratic");
        std::cout<<"Taylor ratio="<<ratio<<'\n';
    }
    trajectory.steps.front().previous_jacobian.pop_back();
    bool rejected=false;try{transient_adjoint_gradient(trajectory.initial,trajectory.steps);}catch(const std::invalid_argument&){rejected=true;}
    ensure(rejected,"invalid step accepted");
}
