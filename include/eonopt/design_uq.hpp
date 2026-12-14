#pragma once
#include "eonopt/laplace.hpp"
#include <array>
#include <numeric>

namespace eonopt {
struct FunctionalCovariance {
    Matrix covariance;
    std::size_t actions=0;
    double max_residual=0.,max_symmetry_error=0.;
};
// G H^{-1} G^T, one audited precision solve per functional gradient.
// Output space is small; no parameter-size covariance is materialized.
inline FunctionalCovariance functional_covariance(const Model& H,const Matrix& G,
        const PrecisionOptions& options={},double symmetry_tolerance=1e-8){
    using namespace precision_detail;
    require(!G.empty()&&!G.front().empty()&&G.size()<=256&&std::isfinite(symmetry_tolerance)&&symmetry_tolerance>0.,"invalid functional covariance dimensions/tolerance");
    const auto n=G.front().size(),m=G.size();for(const auto& g:G)check(g,n);
    FunctionalCovariance out;out.covariance.assign(m,Vector(m));
    for(std::size_t j=0;j<m;++j){
        auto s=solve_precision(H,G[j],options);
        if(!s.converged)throw std::runtime_error("functional covariance precision solve failed");
        if(s.actions>std::numeric_limits<std::size_t>::max()-out.actions)throw std::overflow_error("covariance action count");
        out.actions+=s.actions;out.max_residual=std::max(out.max_residual,s.residual_norm);
        for(std::size_t i=0;i<m;++i)out.covariance[i][j]=inner(G[i],s.solution);
        if(out.covariance[j][j]<0.)throw std::domain_error("negative functional variance");
    }
    for(std::size_t i=0;i<m;++i)for(std::size_t j=0;j<i;++j){
        auto& a=out.covariance[i][j];auto& b=out.covariance[j][i];
        const double scale=std::max({std::abs(a),std::abs(b),std::sqrt(out.covariance[i][i])*std::sqrt(out.covariance[j][j]),1e-300});
        const double error=std::abs(a/scale-b/scale);out.max_symmetry_error=std::max(out.max_symmetry_error,error);
        if(error>symmetry_tolerance)throw std::domain_error("functional covariance symmetry gate");
        a=b=.5*a+.5*b;
    }
    return out;
}

enum class DesignCriterion { a_optimal, d_optimal };
struct ScalarSensor {Vector gradient;double noise_variance;};
struct SensorDesign {
    std::vector<std::size_t> selected;
    Vector marginal_gain;
    std::size_t actions=0,solves=0;
    bool budget_exhausted=false;
};
// Greedy local linear-Gaussian independent-sensor design. With C=H^{-1},
// D gain=log(1+a^T C a/sigma^2), A gain=||C a||^2/(sigma^2+a^T C a).
// A criterion uses Euclidean parameter trace in declared coordinates.
// Recompute against the UPDATED precision, not independent initial scores.
// A partially scored round is never accepted when the action budget expires.
inline SensorDesign greedy_sensor_design(const Model& prior,const std::vector<ScalarSensor>& sensors,
        std::size_t count,DesignCriterion criterion,std::size_t max_actions,const PrecisionOptions& options={}){
    using namespace precision_detail;
    require(bool(prior)&&!sensors.empty()&&count<=sensors.size()&&max_actions>0&&
        (criterion==DesignCriterion::a_optimal||criterion==DesignCriterion::d_optimal),"invalid sensor design setup");
    const auto n=sensors.front().gradient.size();require(n>0,"empty sensor gradient");
    for(const auto& s:sensors){check(s.gradient,n);require(std::isfinite(s.noise_variance)&&s.noise_variance>0.,"positive sensor noise required");}
    SensorDesign out;std::vector<bool> used(sensors.size());struct Limit{};
    Model H=[&](const Vector& x){
        if(out.actions==max_actions)throw Limit{};
        ++out.actions;auto y=prior(x);check(y,n);
        for(auto i:out.selected){const auto& a=sensors[i];const double t=inner(a.gradient,x)/a.noise_variance;
            for(std::size_t j=0;j<n;++j)y[j]+=t*a.gradient[j];}
        check(y,n);return y;
    };
    for(std::size_t k=0;k<count;++k){
        std::size_t best=sensors.size();double gain=0.;
        try{for(std::size_t i=0;i<sensors.size();++i)if(!used[i]){
            const auto& a=sensors[i];++out.solves;auto s=solve_precision(H,a.gradient,options);
            if(!s.converged)throw std::runtime_error("sensor design precision solve failed");
            const double q=inner(a.gradient,s.solution);if(q<0.)throw std::domain_error("negative sensor variance");
            double v;
            if(criterion==DesignCriterion::d_optimal){
                v=q>a.noise_variance?std::log(q)-std::log(a.noise_variance)+std::log1p(a.noise_variance/q):std::log1p(q/a.noise_variance);
            }else{
                const double scale=std::max(q,a.noise_variance),z=norm(s.solution)/std::sqrt(scale);
                v=z*z/(q/scale+a.noise_variance/scale);
            }
            if(!std::isfinite(v)||v<0.)throw std::domain_error("invalid sensor gain");
            if(best==sensors.size()||v>gain){best=i;gain=v;}
        }}catch(const Limit&){out.budget_exhausted=true;return out;}
        if(best==sensors.size()||gain==0.)break;
        used[best]=true;out.selected.push_back(best);out.marginal_gain.push_back(gain);
    }
    return out;
}

// Fixed Gaussian error model y = f(p) + bias + e_obs + e_model.
// Independent sources: observation covariance R (SPD), discrepancy factor
// B (possibly rectangular) gives D=B B^T (PSD). Caller calibrates both.
// No statistical separation/estimation from the same observations is implied.
class CorrelatedGaussian {
    Matrix lower_;Vector bias_;double logdet_=0.;
public:
    CorrelatedGaussian(Matrix observation_covariance,const Matrix& discrepancy_factor={},Vector bias={}){
        using namespace precision_detail;
        const auto n=observation_covariance.size();require(n>0&&n<=1024,"invalid error covariance dimension");
        for(const auto& row:observation_covariance)check(row,n);
        if(!discrepancy_factor.empty()){
            require(discrepancy_factor.size()==n,"discrepancy rows");const auto r=discrepancy_factor.front().size();
            for(const auto& row:discrepancy_factor)check(row,r);
        }
        if(bias.empty())bias.assign(n,0.);
        check(bias,n);bias_=std::move(bias);
        auto factor=[&](const Matrix& a){
            Matrix L(n,Vector(n));
            for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<=i;++j){
                double z=a[i][j];for(std::size_t k=0;k<j;++k)z-=L[i][k]*L[j][k];
                if(i==j){if(!(z>0.)||!std::isfinite(z))throw std::domain_error("error covariance not SPD");L[i][i]=std::sqrt(z);}
                else L[i][j]=z/L[j][j];
            }
            for(const auto& row:L)check(row,n);
            return L;
        };
        for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<i;++j){
            double& a=observation_covariance[i][j];double& b=observation_covariance[j][i];
            const double s=std::max({std::abs(a),std::abs(b),1e-300});
            require(std::abs(a/s-b/s)<=1e-12,"asymmetric observation covariance");a=b=.5*a+.5*b;
        }
        lower_=factor(observation_covariance); // check R even if D could hide an invalid R
        if(!discrepancy_factor.empty()){
            for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<=i;++j){
                double v=observation_covariance[i][j]+inner(discrepancy_factor[i],discrepancy_factor[j]);
                if(!std::isfinite(v))throw std::domain_error("total covariance overflow");
                observation_covariance[i][j]=observation_covariance[j][i]=v;
            }
            lower_=factor(observation_covariance);
        }
        for(std::size_t i=0;i<n;++i)logdet_+=2.*std::log(lower_[i][i]);
        if(!std::isfinite(logdet_))throw std::domain_error("error log determinant overflow");
    }
    std::size_t size()const noexcept{return bias_.size();}
    double log_determinant()const noexcept{return logdet_;}
    Vector whiten(Vector r)const{
        precision_detail::check(r,size());
        for(std::size_t i=0;i<size();++i){for(std::size_t j=0;j<i;++j)r[i]-=lower_[i][j]*r[j];r[i]/=lower_[i][i];}
        precision_detail::check(r,size());return r;
    }
    Vector precision(Vector r)const{
        r=whiten(std::move(r));for(std::size_t i=size();i-->0;){for(std::size_t j=i+1;j<size();++j)r[i]-=lower_[j][i]*r[j];r[i]/=lower_[i][i];}
        precision_detail::check(r,size());return r;
    }
    double negative_log_likelihood(const Vector& prediction,const Vector& observed)const{
        using namespace precision_detail;
        check(prediction,size());check(observed,size());Vector r(size());
        for(std::size_t i=0;i<size();++i)r[i]=prediction[i]+bias_[i]-observed[i];
        r=whiten(std::move(r));const double v=.5*(inner(r,r)+logdet_+static_cast<double>(size())*std::log(2.*std::acos(-1.)));
        if(!std::isfinite(v))throw std::domain_error("nonfinite Gaussian likelihood");
        return v;
    }
};

struct FidelityScreen {
    std::array<std::vector<std::size_t>,3> indices;
    std::array<Vector,3> values;
    std::size_t best_high=0; // index into original candidate pool
    double declared_cost=0.;
};
// Nested 3-level deterministic screening (e.g. 0D/1D/3D callbacks).
// Objectives must be comparable; each level can apply its own error model.
// Exact budgets per level, no predicted value is published as high fidelity.
// Ranking can miss the global high-fidelity optimum; this is a warm-start
// adapter, not a multilevel posterior or a trust-region error certificate.
inline FidelityScreen three_level_screen(const std::array<ScalarModel,3>& model,const Matrix& candidates,
        const std::array<std::size_t,3>& counts,const std::array<double,3>& costs,double budget){
    using namespace precision_detail;
    require(!candidates.empty()&&!candidates.front().empty()&&counts[0]==candidates.size()&&counts[0]>=counts[1]&&counts[1]>=counts[2]&&counts[2]>0&&std::isfinite(budget)&&budget>0.,"invalid fidelity screen counts");
    const auto n=candidates.front().size();Matrix sorted=candidates;
    for(const auto& x:sorted)check(x,n);
    std::sort(sorted.begin(),sorted.end());require(std::adjacent_find(sorted.begin(),sorted.end())==sorted.end(),"duplicate fidelity candidate");
    FidelityScreen out;long double total=0.;
    for(std::size_t l=0;l<3;++l){require(bool(model[l])&&std::isfinite(costs[l])&&costs[l]>0.,"invalid fidelity callback/cost");total+=static_cast<long double>(counts[l])*costs[l];}
    require(total<=budget,"insufficient fidelity budget");out.declared_cost=static_cast<double>(total);
    auto pool=std::vector<std::size_t>(counts[0]);std::iota(pool.begin(),pool.end(),0);
    for(std::size_t l=0;l<3;++l){
        pool.resize(counts[l]);out.indices[l]=pool;auto& y=out.values[l];y.reserve(pool.size());
        for(auto i:pool){double v=model[l](candidates[i]);if(!std::isfinite(v))throw std::domain_error("nonfinite fidelity objective");y.push_back(v);}
        std::vector<std::size_t> order(pool.size());std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](auto a,auto b){return y[a]==y[b]?pool[a]<pool[b]:y[a]<y[b];});
        std::vector<std::size_t> next;next.reserve(pool.size());for(auto i:order)next.push_back(pool[i]);pool=std::move(next);
    }
    out.best_high=pool.front();return out;
}
} // namespace eonopt
