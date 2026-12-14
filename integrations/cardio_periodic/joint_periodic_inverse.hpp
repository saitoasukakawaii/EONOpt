#pragma once
#include "periodic_inverse.hpp"
#include <eonopt/scaled_joint.hpp>
#include <eonopt/prospective_experiments.hpp>
#include <eonopt/physical_unit_map.hpp>

namespace eonopt::periodic_cardio {
struct ParameterBinding {
    std::string local_label;
    std::size_t global_column;
    // Explicit global physical -> native local physical multiplier.
    double global_to_local=1.;
};

inline std::pair<std::vector<std::size_t>,PhysicalUnitMap> periodic_binding(
        const Model& model,const std::vector<ParameterBinding>& bindings,std::size_t rows){
    const auto& labels=model.parameter_labels();
    require(bindings.size()==labels.size()&&rows==model.observation_count(),
            "Periodic joint binding or observation count");
    std::vector<std::size_t> columns;
    Vector factors;
    for(std::size_t j=0;j<labels.size();++j){
        require(bindings[j].local_label==labels[j],"Periodic joint local parameter order mismatch");
        require(std::find(columns.begin(),columns.end(),bindings[j].global_column)==columns.end(),
                "Repeated periodic global column");
        columns.push_back(bindings[j].global_column);
        factors.push_back(bindings[j].global_to_local);
    }
    return {std::move(columns),PhysicalUnitMap(std::move(factors))};
}

// Model consumes local native physical coordinates. The unit map pulls its
// exact Jacobian into global physical coordinates. ScaledJointProblem then
// applies the linear/log coordinate derivative exactly once.
inline JointExperiment bind_periodic(std::string name,ExperimentRole role,
        Model model,const std::vector<ParameterBinding>& bindings,
        std::size_t rows,double weight){
    auto mapped=periodic_binding(model,bindings,rows);
    return {std::move(name),role,std::move(mapped.first),rows,weight,
            [m=std::move(model),units=std::move(mapped.second)](const Vector& physical){
                auto result=m.evaluate(units.local_values(physical));
                return ResidualBlock{std::move(result.residual),units.pullback(std::move(result.jacobian))};
            }};
}

// Design-only models have fixed observation layouts and sigmas. Discard
// residuals; no prospective measurement is acquired.
inline ProspectiveExperiment bind_periodic_prospective(std::string name,
        Model model,const std::vector<ParameterBinding>& bindings,
        std::size_t rows,std::size_t cost,double weight){
    auto mapped=periodic_binding(model,bindings,rows);
    return {std::move(name),std::move(mapped.first),rows,cost,weight,
            [m=std::move(model),units=std::move(mapped.second)](const Vector& physical){
                auto result=m.evaluate(units.local_values(physical));
                return units.pullback(std::move(result.jacobian));
            }};
}

// Programmatic entry point: caller constructs supported native Models with
// explicit phase charts, seeds and native observation units. No file parser
// or arbitrary hybrid/event model support is implied by this interface.
struct PeriodicExperiment {
    std::string name;
    ExperimentRole role;
    Model model;
    std::vector<ParameterBinding> bindings;
    double weight=1.;
};
struct PeriodicJointResult {
    ScaledJointFitResult training;
    JointLinearization holdout;
    std::size_t holdout_model_evaluations;
};
inline ScaledJointProblem make_periodic_problem(ParameterSpace space,
        std::vector<PeriodicExperiment> experiments){
    std::vector<JointExperiment> bound;
    bound.reserve(experiments.size());
    for(auto& e:experiments){
        const auto rows=e.model.observation_count();
        bound.push_back(bind_periodic(std::move(e.name),e.role,std::move(e.model),
                                     e.bindings,rows,e.weight));
    }
    return ScaledJointProblem(std::move(space),std::move(bound));
}
inline void validate_periodic_budget(const ScaledJointProblem& problem,
        std::size_t training_budget,std::size_t holdout_budget,const TrustOptions& options){
    const auto& unit=problem.unit_problem();
    const auto held=unit.holdout_count();
    require(held>0&&holdout_budget>=held&&training_budget>=unit.training_count()&&
            options.max_evaluations>0,"Insufficient periodic training or holdout budget");
}
inline PeriodicJointResult fit_periodic_problem(const ScaledJointProblem& problem,const Vector& initial,
        std::size_t training_budget,std::size_t holdout_budget,const TrustOptions& options={}){
    validate_periodic_budget(problem,training_budget,holdout_budget,options);
    const auto held=problem.unit_problem().holdout_count();
    auto fit=fit_scaled_joint(problem,initial,training_budget,options);
    // Explicit separate evaluation, including for nonstationary results.
    // No holdout enters the optimizer objective or derivative.
    auto holdout=problem.linearize_physical(fit.physical,ExperimentRole::holdout);
    return {std::move(fit),std::move(holdout),held};
}
inline PeriodicJointResult fit_periodic_models(ParameterSpace space,
        std::vector<PeriodicExperiment> experiments,const Vector& initial,
        std::size_t training_budget,std::size_t holdout_budget,const TrustOptions& options={}){
    const auto problem=make_periodic_problem(std::move(space),std::move(experiments));
    return fit_periodic_problem(problem,initial,training_budget,holdout_budget,options);
}
} // namespace eonopt::periodic_cardio
