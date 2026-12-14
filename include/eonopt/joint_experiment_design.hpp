#pragma once
#include "eonopt/joint_information.hpp"
#include <optional>

namespace eonopt {
// All rows use the same optimizer coordinates and are already whitened.
// Costs are declared integer units; candidate blocks are indivisible.
struct ExperimentCandidate {
    std::string name;
    Matrix jacobian;
    std::size_t cost;
};
struct ExperimentDesignOptions {
    std::size_t budget=0,max_selected=16,max_factorizations=1024;
    double rank_relative_tolerance=1e-8,min_logdet_gain=1e-10;
};
enum class ExperimentDesignStop { selection_limit, budget_limit, rank_stalled,
                                  no_gain, all_selected, factorization_limit };
struct ExperimentDesignStep {
    std::size_t index,cost,data_rank,augmented_rank;
    std::optional<double> logdet_gain; // absent until both precisions have full rank
};
struct ExperimentDesignResult {
    std::size_t initial_data_rank=0,initial_augmented_rank=0;
    std::size_t final_data_rank=0,final_augmented_rank=0;
    std::size_t spent=0,factorizations=0;
    std::vector<ExperimentDesignStep> selected;
    ExperimentDesignStop stop=ExperimentDesignStop::selection_limit;
};
namespace experiment_design_detail {
struct Limit {};
struct Score {
    std::size_t data_rank=0,augmented_rank=0;
    std::optional<long double> logdet;
};
inline long double logdet(const information_detail::QR& qr){
    long double value=0.;
    for(std::size_t j=0;j<qr.r.size();++j)
        value+=2.*(std::log(std::abs(qr.r[j][j]))+std::log(qr.scale));
    if(!std::isfinite(value))throw std::domain_error("Invalid information log determinant");
    return value;
}
} // namespace experiment_design_detail

// Greedy rank-first, then D-optimal gain/cost. For a singular augmented
// precision there is no log determinant gain: compare rank improvements,
// prefer lower cost and finally the original candidate order. Full-rank
// scoring uses the updated QR of all selected rows plus the new block.
// Data rank is diagnostic and never hidden by prior regularization.
// No model calls, automatic execution, or globally optimal design claim.
inline ExperimentDesignResult greedy_experiment_design(const Matrix& baseline,
        const std::vector<ExperimentCandidate>& candidates,const Vector& prior,
        const ExperimentDesignOptions& options){
    using trust_detail::require;
    using namespace experiment_design_detail;
    require(!baseline.empty()&&!baseline.front().empty(),"Empty experiment-design baseline");
    const auto n=baseline.front().size();
    require(n<=64&&!candidates.empty()&&candidates.size()<=128&&options.budget>0&&
            options.max_selected>0&&options.max_selected<=128&&
            options.max_factorizations>=2&&options.max_factorizations<=4096&&
            std::isfinite(options.rank_relative_tolerance)&&options.rank_relative_tolerance>=1e-12&&
            options.rank_relative_tolerance<=1e-2&&std::isfinite(options.min_logdet_gain)&&
            options.min_logdet_gain>0.,"Invalid experiment-design controls");
    std::size_t total_rows=baseline.size();
    require(total_rows<=100000/n,"Experiment-design cell limit");
    for(const auto& row:baseline)trust_detail::check(row,n);
    std::set<std::string> names;
    for(const auto& candidate:candidates){
        require(!candidate.name.empty()&&names.insert(candidate.name).second&&candidate.cost>0&&
                !candidate.jacobian.empty(),"Invalid experiment candidate");
        require(candidate.jacobian.size()<=100000/n-total_rows,"Experiment-design cell limit");
        total_rows+=candidate.jacobian.size();
        for(const auto& row:candidate.jacobian)trust_detail::check(row,n);
    }
    Matrix prior_rows;
    if(!prior.empty()){
        trust_detail::check(prior,n);
        for(std::size_t j=0;j<n;++j){
            require(prior[j]>=0.,"Negative experiment-design prior precision");
            if(prior[j]>0.){Vector row(n);row[j]=std::sqrt(prior[j]);prior_rows.push_back(std::move(row));}
        }
    }
    ExperimentDesignResult out;
    const auto assess=[&](const Matrix& data){
        if(options.max_factorizations-out.factorizations<2)throw Limit{};
        out.factorizations+=2;
        const auto d=information_detail::factor(data,n,options.rank_relative_tolerance);
        Matrix augmented=data;augmented.insert(augmented.end(),prior_rows.begin(),prior_rows.end());
        const auto a=information_detail::factor(augmented,n,options.rank_relative_tolerance);
        Score result{d.diagnostic.rank,a.diagnostic.rank,{}};
        if(result.augmented_rank==n)result.logdet=logdet(a);
        return result;
    };
    Matrix current=baseline;
    Score accepted=assess(current);
    out.initial_data_rank=out.final_data_rank=accepted.data_rank;
    out.initial_augmented_rank=out.final_augmented_rank=accepted.augmented_rank;
    std::vector<bool> used(candidates.size());
    for(;;){
        if(out.selected.size()==candidates.size()){out.stop=ExperimentDesignStop::all_selected;break;}
        if(out.selected.size()==options.max_selected){out.stop=ExperimentDesignStop::selection_limit;break;}
        std::size_t best=candidates.size();Score best_score;long double best_rate=0.;
        std::optional<double> best_gain;bool affordable=false;
        try{
            for(std::size_t i=0;i<candidates.size();++i)if(!used[i]){
                const auto& c=candidates[i];
                if(c.cost>options.budget-out.spent)continue;
                affordable=true;
                Matrix trial=current;trial.insert(trial.end(),c.jacobian.begin(),c.jacobian.end());
                const auto score=assess(trial);
                // Relative rank can decrease when a very large new column
                // changes the pivot scale. Reject this numerical regression.
                if(score.data_rank<accepted.data_rank||score.augmented_rank<accepted.augmented_rank)continue;
                if(!accepted.logdet){
                    if(score.augmented_rank<=accepted.augmented_rank)continue;
                    if(best==candidates.size()||score.augmented_rank>best_score.augmented_rank||
                       (score.augmented_rank==best_score.augmented_rank&&c.cost<candidates[best].cost)){
                        best=i;best_score=score;best_gain.reset();
                    }
                }else{
                    if(!score.logdet)continue;
                    const long double gain=*score.logdet-*accepted.logdet;
                    if(!std::isfinite(gain))throw std::domain_error("Nonfinite design gain");
                    if(gain< -options.min_logdet_gain)throw std::domain_error("Information determinant decreased");
                    if(gain<=options.min_logdet_gain)continue;
                    const long double rate=gain/static_cast<long double>(c.cost);
                    if(best==candidates.size()||rate>best_rate){
                        best=i;best_score=score;best_rate=rate;
                        best_gain=information_detail::checked(gain);
                    }
                }
            }
        }catch(const Limit&){out.stop=ExperimentDesignStop::factorization_limit;break;}
        // A partially scored round cannot alter the selected design.
        if(best==candidates.size()){
            out.stop=!affordable?ExperimentDesignStop::budget_limit:
                (accepted.logdet?ExperimentDesignStop::no_gain:ExperimentDesignStop::rank_stalled);
            break;
        }
        const auto& c=candidates[best];used[best]=true;out.spent+=c.cost;
        current.insert(current.end(),c.jacobian.begin(),c.jacobian.end());
        accepted=best_score;
        out.final_data_rank=accepted.data_rank;out.final_augmented_rank=accepted.augmented_rank;
        out.selected.push_back({best,c.cost,accepted.data_rank,accepted.augmented_rank,best_gain});
    }
    return out;
}
} // namespace eonopt
