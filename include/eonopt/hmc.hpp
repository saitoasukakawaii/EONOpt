#pragma once
#include "eonopt/inference.hpp"
namespace eonopt {
struct HmcOptions {std::size_t draws=1000,warmup=500,leapfrog_steps=10;double step=.03,target_acceptance=.8,min_step=1e-5,max_step=.25;std::uint64_t seed=1;};
struct HmcResult {Chain chain;double final_step,warmup_acceptance,sampling_acceptance;};
using LogDensityGradient=std::function<std::pair<double,Vector>(const Vector&)>;
// Reflect a unit-cube position and its conjugate momentum across hard bounds.
// This is exact free-flight reflection, not clipping, and preserves reversibility.
inline void reflect_unit(double& position,double& momentum){
    require_finite({position,momentum});
    double phase=std::fmod(position,2.);if(phase<0)phase+=2.;
    if(phase>1){position=2-phase;momentum=-momentum;}else position=phase;
    // At an exact wall the outgoing momentum must point into the interval.
    if(position==0&&momentum<0)momentum=-momentum;
    if(position==1&&momentum>0)momentum=-momentum;
}
// Diagonal-mass HMC with a bounded unit-coordinate target and a gradient
// of log density w.r.t. those coordinates. Adapt step size during warmup
// only; freeze it for retained samples. No NUTS or dense mass adaptation.
inline HmcResult hamiltonian_monte_carlo(const LogDensityGradient& logp,const Vector& initial,const Vector& mass,const HmcOptions& o={}){
    ensure(bool(logp)&&!initial.empty()&&mass.size()==initial.size()&&o.draws>0&&o.leapfrog_steps>0&&o.leapfrog_steps<=10000&&o.warmup<=std::numeric_limits<std::size_t>::max()-o.draws,"invalid HMC setup");
    require_finite({o.step,o.target_acceptance,o.min_step,o.max_step});ensure(o.min_step>0&&o.min_step<=o.step&&o.step<=o.max_step&&o.target_acceptance>0&&o.target_acceptance<1,"HMC step or acceptance");
    inference_detail::unit_point(initial,initial.size());require_finite(mass);for(double m:mass)ensure(m>0,"HMC mass");
    auto x=initial;auto base=logp(x);ensure(std::isfinite(base.first)&&base.second.size()==x.size(),"invalid initial HMC density");require_finite(base.second);
    std::mt19937_64 gen(o.seed);std::normal_distribution<double> normal;std::uniform_real_distribution<double> uniform(0,1);
    HmcResult result{{{},o.warmup+o.draws,0,1},o.step,0,0};result.chain.samples.reserve(o.draws);
    auto kinetic=[&](const Vector& p){double k=0;for(std::size_t j=0;j<p.size();++j)k+=.5*p[j]*p[j]/mass[j];return k;};
    std::size_t warm_accept=0,sample_accept=0;
    double step=o.step;
    for(std::size_t iter=0;iter<result.chain.proposed;++iter){
        Vector z=x,p(x.size());for(std::size_t j=0;j<p.size();++j)p[j]=std::sqrt(mass[j])*normal(gen);
        const double initial_energy=-base.first+kinetic(p);auto q=base;bool valid=std::isfinite(initial_energy);
        for(std::size_t k=0;k<o.leapfrog_steps&&valid;++k){
            for(std::size_t j=0;j<p.size();++j){p[j]+=.5*step*q.second[j];z[j]+=step*p[j]/mass[j];if(!std::isfinite(z[j])||!std::isfinite(p[j])){valid=false;break;}reflect_unit(z[j],p[j]);}
            if(!valid)break;
            q=logp(z);++result.chain.target_evaluations;
            ensure(!std::isnan(q.first)&&q.first!=std::numeric_limits<double>::infinity()&&q.second.size()==p.size(),"invalid HMC density callback");
            if(!std::isfinite(q.first)){valid=false;break;}require_finite(q.second);
            for(std::size_t j=0;j<p.size();++j)p[j]+=.5*step*q.second[j];
        }
        double loga=valid?initial_energy+q.first-kinetic(p):-std::numeric_limits<double>::infinity();
        double probability=std::isfinite(loga)?std::exp(std::min(0.,loga)):0.;
        if(uniform(gen)<probability){x=std::move(z);base=std::move(q);++result.chain.accepted;if(iter<o.warmup)++warm_accept;else ++sample_accept;}
        if(iter<o.warmup){
            double rate=.6/std::sqrt(1.+iter/10.);
            step=std::clamp(step*std::exp(rate*(probability-o.target_acceptance)),o.min_step,o.max_step);
        }else result.chain.samples.push_back(x);
    }
    result.final_step=step;result.warmup_acceptance=o.warmup?double(warm_accept)/o.warmup:0;result.sampling_acceptance=double(sample_accept)/o.draws;return result;
}
}
