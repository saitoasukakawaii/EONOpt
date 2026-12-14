#pragma once
#include "eonopt/scaled_joint.hpp"
#include "eonopt/joint_information.hpp"

namespace eonopt {
struct PhysicalGaussianPrior {double mean,sd;};
using PhysicalPriors=std::vector<std::optional<PhysicalGaussianPrior>>;
struct PriorRows {Vector residual,diagonal;};

inline void validate_physical_priors(const ParameterSpace& space,const PhysicalPriors& priors){
    using trust_detail::require;
    require(priors.size()==space.size(),"Prior dimension mismatch");
    for(std::size_t j=0;j<priors.size();++j)if(priors[j]){
        const auto p=*priors[j];const auto b=space.parameters()[j];
        require(std::isfinite(p.mean)&&p.mean>=b.lower&&p.mean<=b.upper&&
                std::isfinite(p.sd)&&p.sd>0.,"Invalid physical prior");
    }
}
inline PriorRows physical_prior_rows(const ParameterSpace& space,const PhysicalPriors& priors,
        const Vector& unit){
    validate_physical_priors(space,priors);
    const auto x=space.denormalize(unit),d=space.physical_per_unit(unit);
    PriorRows out{Vector(x.size()),Vector(x.size())};
    for(std::size_t j=0;j<x.size();++j)if(priors[j]){
        out.residual[j]=static_cast<double>((static_cast<long double>(x[j])-priors[j]->mean)/priors[j]->sd);
        out.diagonal[j]=d[j]/priors[j]->sd;
        const double precision=out.diagonal[j]*out.diagonal[j];
        trust_detail::require(std::isfinite(out.residual[j])&&std::isfinite(precision)&&precision>0.,
                              "Unrepresentable physical prior");
    }
    return out;
}
struct PhysicalMapResult {
    ScaledJointFitResult training;
    JointLinearization data;
    PriorRows prior;
    LocalInformation information;
};
// The prior is evaluated analytically in physical coordinates and pulled
// back once. Never register a prior as a model or as data observations.
// Reuse the accepted training snapshot for rank/UQ without dispatch.
inline PhysicalMapResult fit_physical_map(const ScaledJointProblem& problem,const Vector& initial,
        const PhysicalPriors& priors,std::size_t model_budget,const TrustOptions& options={}){
    using trust_detail::require;
    const auto& space=problem.space();const auto& unit=problem.unit_problem();
    const auto n=space.size(),nt=unit.training_count();
    require(nt>0&&model_budget>=nt&&options.max_evaluations>0,"Insufficient MAP model budget");
    require(n<=64,"MAP information dimension limit");
    const auto z0=space.normalize(initial);
    (void)physical_prior_rows(space,priors,z0);
    TrustOptions control=options;
    // Smooth deterministic least squares may have a nonzero MAP minimum.
    // Use resolved projected gradients only in the tiny roundoff regime.
    control.roundoff_polish=true;
    control.max_evaluations=std::min(control.max_evaluations,model_budget/nt);
    struct Snapshot {Vector z;JointLinearization data;PriorRows prior;};
    std::optional<Snapshot> current,trial;
    std::size_t evaluations=0;
    const auto find=[&](const Vector& z)->const Snapshot*{
        if(current&&current->z==z)return &*current;
        if(trial&&trial->z==z)return &*trial;
        return nullptr;
    };
    const auto fg=[&](const Vector& z,Vector& g){
        const auto* s=find(z);
        if(!s){
            auto p=physical_prior_rows(space,priors,z);
            require(evaluations<control.max_evaluations,"MAP model budget exhausted");
            auto data=unit.linearize(z,ExperimentRole::training);
            ++evaluations;
            if(!current){current=Snapshot{z,std::move(data),std::move(p)};s=&*current;}
            else{trial=Snapshot{z,std::move(data),std::move(p)};s=&*trial;}
        }
        g=s->data.gradient();
        for(std::size_t j=0;j<n;++j)g[j]+=s->prior.diagonal[j]*s->prior.residual[j];
        trust_detail::check(g,n);
        const double value=s->data.value()+.5*trust_detail::dot(s->prior.residual,s->prior.residual);
        require(std::isfinite(value),"Nonfinite MAP objective");
        return value;
    };
    const auto hv=[&](const Vector& z,const Vector& v){
        if(trial&&trial->z==z)std::swap(current,trial);
        require(current&&current->z==z,"Missing accepted MAP snapshot");
        auto out=current->data.gauss_newton(v);
        for(std::size_t j=0;j<n;++j)out[j]+=current->prior.diagonal[j]*current->prior.diagonal[j]*v[j];
        trust_detail::check(out,n);return out;
    };
    auto optimizer=trust_newton(fg,hv,z0,Vector(n),Vector(n,1.),control);
    const auto* s=find(optimizer.x);require(s!=nullptr,"Missing MAP final snapshot");
    auto physical=space.denormalize(optimizer.x);
    auto data=s->data;auto prior=s->prior;
    Vector precision(n);std::vector<bool> active;
    for(std::size_t j=0;j<n;++j){
        precision[j]=prior.diagonal[j]*prior.diagonal[j];
        active.push_back(optimizer.x[j]<=1e-8||optimizer.x[j]>=1.-1e-8);
    }
    auto info=joint_information(data,precision,space.physical_per_unit(optimizer.x),active);
    // Even an invertible local information matrix is not a posterior
    // approximation about a MAP point if the optimization is nonstationary.
    if(optimizer.stop!=TrustStop::stationary){
        info.covariance.clear();info.physical_covariance.clear();info.correlation.clear();
        info.standard_deviation.clear();info.physical_standard_deviation.clear();
    }
    auto costs=data.costs();
    JointFitResult fit{std::move(optimizer),std::move(costs),evaluations,evaluations*nt};
    return {{std::move(fit),std::move(physical)},std::move(data),std::move(prior),std::move(info)};
}
} // namespace eonopt
