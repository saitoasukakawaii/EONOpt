#pragma once
#include "eonopt/joint_experiment_design.hpp"

namespace eonopt {
// Candidate callbacks return observation-whitened PHYSICAL Jacobians in
// local column order. No observed residuals or synthetic measurements enter
// this design interface. A caller explicitly excludes holdout identities.
using ProspectiveJacobian=std::function<Matrix(const Vector&)>;
struct ProspectiveExperiment {
    std::string name;
    std::vector<std::size_t> columns;
    std::size_t rows,cost;
    double weight;
    ProspectiveJacobian evaluate;
};
struct ProspectiveBlocks {
    Matrix baseline;
    std::vector<ExperimentCandidate> candidates;
    Vector nominal_physical;
    std::size_t model_calls=0;
};
// The caller supplies a training-only snapshot at the declared nominal
// physical point. It must use the same ParameterSpace and weighting as
// the candidate blocks. Holdout labels are reserved and not dispatched.
inline ProspectiveBlocks prospective_blocks(const ParameterSpace& space,const Vector& nominal,
        const JointLinearization& training,const std::vector<ProspectiveExperiment>& candidates,
        const std::vector<std::string>& excluded,std::size_t evaluation_budget){
    using trust_detail::require;
    const auto n=space.size(),m=training.rows();
    require(n>0&&n<=64&&training.dimension()==n&&m>0&&m<=100000/n&&
            !candidates.empty()&&candidates.size()<=128&&candidates.size()<=evaluation_budget,
            "Prospective dimensions or evaluation budget");
    const auto u=space.normalize(nominal),physical=space.denormalize(u),scale=space.physical_per_unit(u);
    std::set<std::string> names;
    for(const auto& c:training.costs())require(names.insert(c.name).second,"Repeated baseline experiment");
    for(const auto& name:excluded)require(!name.empty()&&names.insert(name).second,"Invalid reserved experiment");
    std::size_t rows=m;
    // Complete preflight before any candidate model evaluation.
    for(const auto& c:candidates){
        require(!c.name.empty()&&names.insert(c.name).second&&bool(c.evaluate)&&
                c.cost>0&&c.rows>0&&c.rows<=100000/n-rows&&
                std::isfinite(c.weight)&&c.weight>0.&&!c.columns.empty()&&c.columns.size()<=n,
                "Invalid prospective experiment, reserved name or cell budget");
        rows+=c.rows;std::set<std::size_t> used;
        for(auto j:c.columns)require(j<n&&used.insert(j).second,"Invalid prospective column binding");
    }
    ProspectiveBlocks out;out.nominal_physical=physical;out.baseline=Matrix(m,Vector(n));
    for(std::size_t j=0;j<n;++j){
        Vector e(n);e[j]=1.;const auto column=training.apply(e);
        for(std::size_t i=0;i<m;++i)out.baseline[i][j]=column[i];
    }
    for(const auto& c:candidates){
        Vector local;for(auto j:c.columns)local.push_back(physical[j]);
        auto block=c.evaluate(local);++out.model_calls;
        require(block.size()==c.rows,"Prospective Jacobian row mismatch");
        Matrix global(c.rows,Vector(n));const double w=std::sqrt(c.weight);
        for(std::size_t i=0;i<c.rows;++i){
            trust_detail::check(block[i],c.columns.size());
            for(std::size_t k=0;k<c.columns.size();++k){
                const auto j=c.columns[k];global[i][j]=block[i][k]*scale[j]*w;
            }
            trust_detail::check(global[i],n);
        }
        out.candidates.push_back({c.name,std::move(global),c.cost});
    }
    return out;
}
// Compare the information of a proposed design, not acquired data.
// Only append the blocks that a completed selection round actually chose.
inline Matrix planned_information_rows(const ProspectiveBlocks& blocks,const ExperimentDesignResult& design){
    using trust_detail::require;
    require(!blocks.baseline.empty()&&!blocks.baseline.front().empty(),"Empty prospective baseline");
    Matrix out=blocks.baseline;std::set<std::size_t> used;std::size_t cost=0;
    for(const auto& step:design.selected){
        require(step.index<blocks.candidates.size()&&used.insert(step.index).second&&
                step.cost==blocks.candidates[step.index].cost&&
                step.cost<=std::numeric_limits<std::size_t>::max()-cost,"Invalid planned selection");
        cost+=step.cost;const auto& rows=blocks.candidates[step.index].jacobian;
        out.insert(out.end(),rows.begin(),rows.end());
    }
    require(cost==design.spent,"Planned selection cost mismatch");return out;
}
} // namespace eonopt
