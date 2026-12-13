#include "eonopt/multifidelity.hpp"
#include "eonopt/hmc.hpp"
#include <iostream>
using namespace eonopt;
int main(){
    Matrix pool;for(int i=0;i<=40;++i)pool.push_back({i/40.});
    auto low=[](const Vector& x){return (x[0]-.31)*(x[0]-.31)+.02;};
    auto high=[](const Vector& x){return (x[0]-.37)*(x[0]-.37);};
    std::size_t lc=0,hc=0;
    auto r=multifidelity_search([&](const Vector& x){++lc;return low(x);},[&](const Vector& x){++hc;return high(x);},pool,{{0},{.5},{1}},{.25},{.3},.1,1.,11.1,1.,1.,.04);
    ensure(lc==41&&hc==7&&std::abs(r.cost-11.1)<1e-9&&std::abs(r.high_points[r.best_high][0]-.37)<.055,"multifidelity budget or optimum");
    for(std::size_t i=0;i<r.high_points.size();++i)ensure(r.high_values[i]==high(r.high_points[i]),"predictions published as observations");
    double x=3.25,v=1;reflect_unit(x,v);ensure(x==.75&&v==-1,"multiple-wall reflection");
    auto density=[](const Vector& x){double a=(x[0]-.45)/.07,b=(x[1]-.55)/.08;return std::make_pair(-.5*(a*a+b*b-.6*a*b)/.91,Vector{-(a-.3*b)/(.91*.07),-(b-.3*a)/(.91*.08)});};
    HmcOptions o;o.draws=16000;o.warmup=1500;o.step=.025;o.leapfrog_steps=7;o.max_step=.12;o.seed=71;
    auto h=hamiltonian_monte_carlo(density,{.3,.7},{1,1},o);
    Vector a,b;for(const auto& p:h.chain.samples){a.push_back(p[0]);b.push_back(p[1]);}
    auto sa=summarize(a),sb=summarize(b);double cov=0;for(std::size_t i=0;i<a.size();++i)cov+=(a[i]-sa.mean)*(b[i]-sb.mean)/(a.size()-1);
    ensure(std::abs(sa.mean-.45)<.007&&std::abs(sb.mean-.55)<.007&&std::abs(sa.variance-.0049)<.001&&std::abs(sb.variance-.0064)<.0012&&std::abs(cov-.3*.07*.08)<.0006,"HMC correlated Gaussian posterior");
    ensure(h.sampling_acceptance>.45&&h.sampling_acceptance<=1&&h.final_step>0,"HMC acceptance");
    o.draws=10000;o.warmup=0;o.step=.7;o.max_step=.7;o.leapfrog_steps=5;
    auto uniform=hamiltonian_monte_carlo([](const Vector&){return std::make_pair(0.,Vector{0.});},{.1},{1},o);
    Vector u;for(const auto& p:uniform.chain.samples)u.push_back(p[0]);auto su=summarize(u);
    ensure(std::abs(su.mean-.5)<.02&&std::abs(su.variance-1./12)<.008&&uniform.sampling_acceptance==1,"reflected uniform HMC");
    std::cout<<"Two-fidelity search cost="<<r.cost<<" actual high calls="<<hc<<"; HMC acceptance="<<h.sampling_acceptance<<" PASS\n";
}
