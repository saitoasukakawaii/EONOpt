#pragma once
#include "periodic_inverse.hpp"
#include <eonopt/scaled_joint.hpp>
#include <eonopt/prospective_experiments.hpp>

namespace eonopt::periodic_cardio {
struct ParameterBinding {std::string local_label;std::size_t global_column;};

// Model evaluates physical parameters in its native declared order. The
// scaled joint bridge applies the coordinate derivative once; no surrogate
// finite differences or repeated native solves are used in GN actions.
inline JointExperiment bind_periodic(std::string name,ExperimentRole role,
        Model model,const std::vector<ParameterBinding>& bindings,
        std::size_t rows,double weight){
    const auto& labels=model.parameter_labels();
    require(bindings.size()==labels.size(),"Periodic joint binding count");
    std::vector<std::size_t> columns;
    for(std::size_t j=0;j<labels.size();++j){
        require(bindings[j].local_label==labels[j],"Periodic joint local parameter order mismatch");
        columns.push_back(bindings[j].global_column);
    }
    return {std::move(name),role,std::move(columns),rows,weight,
            [m=std::move(model)](const Vector& physical){
                auto result=m.evaluate(physical);
                return ResidualBlock{std::move(result.residual),std::move(result.jacobian)};
            }};
}
// Design-only models use fixed observation layouts and sigmas. Their
// targets are placeholders, not future acquired data. Discard residuals.
inline ProspectiveExperiment bind_periodic_prospective(std::string name,
        Model model,const std::vector<ParameterBinding>& bindings,
        std::size_t rows,std::size_t cost,double weight){
    const auto& labels=model.parameter_labels();
    require(bindings.size()==labels.size(),"Periodic prospective binding count");
    std::vector<std::size_t> columns;
    for(std::size_t j=0;j<labels.size();++j){
        require(bindings[j].local_label==labels[j],"Periodic prospective local parameter order mismatch");
        columns.push_back(bindings[j].global_column);
    }
    return {std::move(name),std::move(columns),rows,cost,weight,
            [m=std::move(model)](const Vector& physical){
                auto result=m.evaluate(physical);
                return std::move(result.jacobian);
            }};
}
} // namespace eonopt::periodic_cardio
