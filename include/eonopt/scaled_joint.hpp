#pragma once
#include "eonopt/joint_least_squares.hpp"

namespace eonopt {
// A joint experiment callback consumes local physical parameters and returns
// already whitened residuals and local physical derivatives. Only this bridge
// applies the linear/log coordinate chain rule. JointProblem then applies the
// declared experiment weight once and scatters local columns.
class ScaledJointProblem {
    ParameterSpace space_;
    JointProblem unit_;
    static JointProblem build(const ParameterSpace& space,std::vector<JointExperiment> experiments){
        std::vector<std::string> names;
        for(const auto& p:space.parameters())names.push_back(p.name);
        for(auto& e:experiments){
            trust_detail::require(bool(e.evaluate)&&!e.columns.empty()&&e.columns.size()<=space.size(),
                                  "Invalid scaled experiment binding");
            std::vector<Parameter> local;
            for(auto j:e.columns){
                trust_detail::require(j<space.size(),"Scaled experiment column out of range");
                local.push_back(space.parameters()[j]);
            }
            ParameterSpace local_space(std::move(local));
            e.evaluate=[s=std::move(local_space),f=std::move(e.evaluate),rows=e.rows](const Vector& u){
                const auto physical=s.denormalize(u),scale=s.physical_per_unit(u);
                auto block=f(physical);
                trust_detail::check(block.residual,rows);
                trust_detail::require(block.jacobian.size()==rows,"Scaled experiment Jacobian rows");
                for(auto& row:block.jacobian){
                    trust_detail::check(row,scale.size());
                    for(std::size_t j=0;j<row.size();++j)row[j]*=scale[j];
                    trust_detail::check(row,scale.size());
                }
                return block;
            };
        }
        return JointProblem(std::move(names),std::move(experiments));
    }
public:
    ScaledJointProblem(ParameterSpace space,std::vector<JointExperiment> experiments)
        :space_(std::move(space)),unit_(build(space_,std::move(experiments))){}
    const ParameterSpace& space()const noexcept{return space_;}
    const JointProblem& unit_problem()const noexcept{return unit_;}
    // Return derivatives in UNIT coordinates, even when queried by physical x.
    JointLinearization linearize_physical(const Vector& x,ExperimentRole role)const{
        return unit_.linearize(space_.normalize(x),role);
    }
};
struct ScaledJointFitResult {JointFitResult fit;Vector physical;};
inline ScaledJointFitResult fit_scaled_joint(const ScaledJointProblem& problem,
        const Vector& initial,std::size_t model_budget,const TrustOptions& options={}){
    const auto n=problem.space().size();
    auto result=fit_joint(problem.unit_problem(),problem.space().normalize(initial),
                          Vector(n),Vector(n,1.),model_budget,options);
    auto physical=problem.space().denormalize(result.optimizer.x);
    return {std::move(result),std::move(physical)};
}
} // namespace eonopt
