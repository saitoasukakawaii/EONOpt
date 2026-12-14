#pragma once
#include "eonopt/trust_newton.hpp"
#include <optional>
#include <set>

namespace eonopt {
// Local residuals are already observation-whitened; derivatives use the
// declared global optimizer coordinates. Experiment weight is an additional
// positive objective multiplier, not an inferred noise variance.
enum class ExperimentRole { training, holdout };
struct ResidualBlock { Vector residual; Matrix jacobian; };
using BlockModel=std::function<ResidualBlock(const Vector&)>;
struct JointExperiment {
    std::string name;
    ExperimentRole role;
    std::vector<std::size_t> columns;
    std::size_t rows;
    double weight;
    BlockModel evaluate;
};
struct ExperimentCost {std::string name;std::size_t rows;double objective;};

class JointProblem;
class JointLinearization {
    friend class JointProblem;
    struct Block {std::vector<std::size_t> columns;ResidualBlock data;};
    std::size_t dimension_=0,rows_=0;
    std::vector<Block> blocks_;
    std::vector<ExperimentCost> costs_;
    double value_=0.;
    static double checked(long double x){
        const double y=static_cast<double>(x);
        if(!std::isfinite(y))throw std::domain_error("Nonfinite joint statistic");
        return y;
    }
public:
    std::size_t rows()const noexcept{return rows_;}
    std::size_t dimension()const noexcept{return dimension_;}
    double value()const noexcept{return value_;}
    const std::vector<ExperimentCost>& costs()const noexcept{return costs_;}
    Vector residual()const{
        Vector out;out.reserve(rows_);
        for(const auto& b:blocks_)out.insert(out.end(),b.data.residual.begin(),b.data.residual.end());
        return out;
    }
    Vector apply(const Vector& v)const{
        trust_detail::check(v,dimension_);Vector out;out.reserve(rows_);
        for(const auto& b:blocks_)for(const auto& row:b.data.jacobian){
            long double sum=0.;
            for(std::size_t j=0;j<row.size();++j)sum+=static_cast<long double>(row[j])*v[b.columns[j]];
            out.push_back(checked(sum));
        }
        return out;
    }
    Vector transpose(const Vector& w)const{
        trust_detail::check(w,rows_);std::vector<long double> sums(dimension_);std::size_t offset=0;
        for(const auto& b:blocks_){
            for(const auto& row:b.data.jacobian){
                for(std::size_t j=0;j<row.size();++j)sums[b.columns[j]]+=static_cast<long double>(row[j])*w[offset];
                ++offset;
            }
        }
        Vector out;out.reserve(dimension_);for(auto x:sums)out.push_back(checked(x));return out;
    }
    Vector gradient()const{return transpose(residual());}
    Vector gauss_newton(const Vector& v)const{return transpose(apply(v));}
};

class JointProblem {
    std::vector<std::string> parameters_;
    std::vector<JointExperiment> experiments_;
    std::size_t training_=0,holdout_=0;
public:
    JointProblem(std::vector<std::string> parameters,std::vector<JointExperiment> experiments)
        :parameters_(std::move(parameters)),experiments_(std::move(experiments)){
        using trust_detail::require;
        const auto n=parameters_.size();
        require(n>0&&n<=256&&!experiments_.empty()&&experiments_.size()<=128,"Invalid joint dimensions");
        std::set<std::string> names,labels;
        for(const auto& p:parameters_)require(!p.empty()&&names.insert(p).second,"Duplicate or empty joint parameter");
        std::vector<bool> covered(n);std::size_t rows=0,cells=0;
        for(const auto& e:experiments_){
            require(!e.name.empty()&&labels.insert(e.name).second&&bool(e.evaluate),"Invalid joint experiment name or callback");
            require(e.role==ExperimentRole::training||e.role==ExperimentRole::holdout,"Invalid experiment role");
            require(e.rows>0&&e.rows<=100000&&!e.columns.empty()&&e.columns.size()<=n&&
                    std::isfinite(e.weight)&&e.weight>0.,"Invalid experiment shape or weight");
            require(e.rows<=100000-rows&&e.rows*e.columns.size()<=1000000-cells,"Joint snapshot size limit");
            rows+=e.rows;cells+=e.rows*e.columns.size();std::set<std::size_t> used;
            for(auto j:e.columns){
                require(j<n&&used.insert(j).second,"Invalid or repeated local parameter binding");
                if(e.role==ExperimentRole::training)covered[j]=true;
            }
            if(e.role==ExperimentRole::training)++training_;else ++holdout_;
        }
        require(training_>0&&std::all_of(covered.begin(),covered.end(),[](bool x){return x;}),
                "Each global parameter needs a training binding");
    }
    const std::vector<std::string>& parameters()const noexcept{return parameters_;}
    std::size_t training_count()const noexcept{return training_;}
    std::size_t holdout_count()const noexcept{return holdout_;}
    JointLinearization linearize(const Vector& x,ExperimentRole role)const{
        using trust_detail::require;
        trust_detail::check(x,parameters_.size());
        require((role==ExperimentRole::training&&training_>0)||(role==ExperimentRole::holdout&&holdout_>0),
                "No experiments for requested role");
        JointLinearization out;out.dimension_=x.size();long double sum=0.;
        for(const auto& e:experiments_)if(e.role==role){
            Vector local;local.reserve(e.columns.size());for(auto j:e.columns)local.push_back(x[j]);
            auto data=e.evaluate(local); // exceptions propagate, never fabricate a residual
            trust_detail::check(data.residual,e.rows);
            require(data.jacobian.size()==e.rows,"Experiment changed residual/Jacobian layout");
            const double weight=std::sqrt(e.weight);long double cost=0.;
            for(auto& row:data.jacobian){
                trust_detail::check(row,e.columns.size());
                for(auto& v:row)v*=weight;
                trust_detail::check(row,e.columns.size());
            }
            for(auto& v:data.residual){v*=weight;cost+=.5L*static_cast<long double>(v)*v;}
            trust_detail::check(data.residual,e.rows);
            out.costs_.push_back({e.name,e.rows,JointLinearization::checked(cost)});
            out.rows_+=e.rows;sum+=cost;
            out.blocks_.push_back({e.columns,std::move(data)});
        }
        out.value_=JointLinearization::checked(sum);return out;
    }
};

struct JointFitResult {
    TrustResult optimizer;
    std::vector<ExperimentCost> training_costs;
    std::size_t joint_evaluations=0,model_evaluations=0;
};
// Each complete training evaluation costs training_count() callback calls.
// Limit the optimizer before dispatch so a partial experiment batch is never
// launched due to insufficient budget. Holdout is explicit and never called here.
inline JointFitResult fit_joint(const JointProblem& problem,Vector initial,const Vector& lower,
        const Vector& upper,std::size_t model_budget,const TrustOptions& options={}){
    using trust_detail::require;
    require(initial.size()==problem.parameters().size()&&model_budget>=problem.training_count(),
            "Insufficient joint model budget or wrong initial dimension");
    TrustOptions control=options;
    control.max_evaluations=std::min(control.max_evaluations,model_budget/problem.training_count());
    struct Snapshot {Vector x;JointLinearization data;};
    std::optional<Snapshot> current,trial;
    std::size_t evaluations=0;
    const auto find=[&](const Vector& x)->const JointLinearization*{
        if(current&&current->x==x)return &current->data;
        if(trial&&trial->x==x)return &trial->data;
        return nullptr;
    };
    const auto fg=[&](const Vector& x,Vector& gradient){
        const auto* data=find(x);
        if(!data){
            auto next=problem.linearize(x,ExperimentRole::training);++evaluations;
            if(!current){current=Snapshot{x,std::move(next)};data=&current->data;}
            else{trial=Snapshot{x,std::move(next)};data=&trial->data;}
        }
        gradient=data->gradient();return data->value();
    };
    const auto hv=[&](const Vector& x,const Vector& v){
        if(trial&&trial->x==x)std::swap(current,trial);
        require(current&&current->x==x,"Missing accepted joint linearization");
        return current->data.gauss_newton(v);
    };
    auto result=trust_newton(fg,hv,std::move(initial),lower,upper,control);
    const auto* final=find(result.x);require(final!=nullptr,"Missing final joint snapshot");
    auto costs=final->costs();
    return {std::move(result),std::move(costs),evaluations,evaluations*problem.training_count()};
}
} // namespace eonopt
