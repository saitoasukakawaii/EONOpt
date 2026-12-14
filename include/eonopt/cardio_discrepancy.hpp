#pragma once
#include "eonopt/core.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace eonopt {
// Explicit physical observation contract. A volume slot denotes signed
// integrated inward volume, not a sample of instantaneous flow. Exact
// endpoint and channel matching is required before comparing fidelities.
struct CardioObservationSlot {
    std::string channel,unit;
    double start_s,end_s;
    bool operator==(const CardioObservationSlot& other)const {
        return channel==other.channel&&unit==other.unit&&start_s==other.start_s&&end_s==other.end_s;
    }
};
using CardioObservationLayout=std::vector<CardioObservationSlot>;
struct CardioResponse {
    CardioObservationLayout layout;
    Vector values;
};
inline void validate_cardio_response(const CardioResponse& x){
    if(x.layout.empty()||x.layout.size()!=x.values.size())
        throw std::invalid_argument("cardio response dimensions");
    for(std::size_t i=0;i<x.layout.size();++i){
        const auto& s=x.layout[i];
        if(s.channel.empty()||s.unit.empty()||!std::isfinite(s.start_s)||!std::isfinite(s.end_s)||
           s.start_s<0.||s.end_s<s.start_s||!std::isfinite(x.values[i]))
            throw std::invalid_argument("invalid cardio observation");
        for(std::size_t j=0;j<i;++j)if(s==x.layout[j])
            throw std::invalid_argument("duplicate cardio observation slot");
    }
}
inline void require_cardio_layout(const CardioResponse& a,const CardioResponse& b){
    validate_cardio_response(a);validate_cardio_response(b);
    if(a.layout!=b.layout)throw std::invalid_argument("cardio channel, SI unit or time-window mismatch");
}
// Paired responses of two or three fidelity levels at the SAME declared
// scenario. Model discrepancy = high - low in the observation coordinates.
// Adjacent differences are reported, but total covariance is fitted from
// the paired TOTAL difference; adjacent errors need not be independent.
struct CardioFidelityPair {
    std::string scenario;
    std::vector<CardioResponse> levels;
};
struct PairedCardioDiscrepancy {
    CardioObservationLayout layout;
    std::vector<std::string> training_scenarios;
    Vector bias;
    Matrix factor; // sample covariance = factor*factor^T (possibly low rank)
    Matrix adjacent_mean;
    CardioResponse corrected(const std::string& heldout_scenario,const CardioResponse& low)const{
        validate_cardio_response(low);
        if(heldout_scenario.empty()||std::find(training_scenarios.begin(),training_scenarios.end(),heldout_scenario)!=training_scenarios.end())
            throw std::invalid_argument("held-out scenario overlaps training");
        if(low.layout!=layout||bias.size()!=low.values.size())
            throw std::invalid_argument("discrepancy prediction layout");
        auto out=low;
        for(std::size_t i=0;i<bias.size();++i){
            out.values[i]+=bias[i];if(!std::isfinite(out.values[i]))throw std::overflow_error("discrepancy prediction overflow");
        }
        return out;
    }
};
// No likelihood noise is estimated from these model pairs: measurement
// covariance remains an independent, supplied quantity. The factor can
// be passed to CorrelatedGaussian alongside that measurement covariance.
// Constant bias/covariance model within a specified training regime;
// not a conditional GP, causal error identification, or extrapolation guarantee.
inline PairedCardioDiscrepancy fit_paired_cardio_discrepancy(const std::vector<CardioFidelityPair>& pairs){
    if(pairs.size()<2||pairs.front().levels.size()<2||pairs.front().levels.size()>3)
        throw std::invalid_argument("need at least two paired two/three-level scenarios");
    const auto levels=pairs.front().levels.size();
    const auto& ref=pairs.front().levels.front();
    validate_cardio_response(ref);
    const auto m=ref.values.size(),n=pairs.size();
    if(m>1024||n>4096)throw std::invalid_argument("paired discrepancy exceeds small observation model limit");
    PairedCardioDiscrepancy out;out.layout=ref.layout;out.bias.assign(m,0.);
    out.adjacent_mean.assign(levels-1,Vector(m));
    Matrix total(n,Vector(m));
    std::unordered_set<std::string> seen;
    for(std::size_t k=0;k<n;++k){
        const auto& p=pairs[k];
        if(p.scenario.empty()||!seen.emplace(p.scenario).second||p.levels.size()!=levels)
            throw std::invalid_argument("duplicate scenario or missing fidelity");
        out.training_scenarios.push_back(p.scenario);
        for(const auto& l:p.levels)require_cardio_layout(ref,l);
        for(std::size_t i=0;i<m;++i){
            const double d=p.levels.back().values[i]-p.levels.front().values[i];
            if(!std::isfinite(d))throw std::overflow_error("model discrepancy overflow");
            total[k][i]=d;out.bias[i]+=(d-out.bias[i])/static_cast<double>(k+1);
            for(std::size_t l=0;l+1<levels;++l){
                const double adjacent=p.levels[l+1].values[i]-p.levels[l].values[i];
                auto& a=out.adjacent_mean[l][i];a+=(adjacent-a)/static_cast<double>(k+1);
                if(!std::isfinite(a))throw std::overflow_error("adjacent discrepancy overflow");
            }
        }
    }
    out.factor.assign(m,Vector(n));
    const double denominator=std::sqrt(static_cast<double>(n-1));
    for(std::size_t i=0;i<m;++i){
        if(!std::isfinite(out.bias[i]))throw std::overflow_error("discrepancy mean overflow");
        for(std::size_t k=0;k<n;++k){
            out.factor[i][k]=(total[k][i]-out.bias[i])/denominator;
            if(!std::isfinite(out.factor[i][k]))throw std::overflow_error("discrepancy covariance overflow");
        }
    }
    return out;
}
inline double cardio_squared_error(const CardioResponse& predicted,const CardioResponse& observed,const Vector& scales){
    require_cardio_layout(predicted,observed);
    if(scales.size()!=predicted.values.size())throw std::invalid_argument("cardio scale dimensions");
    long double sum=0.;
    for(std::size_t i=0;i<scales.size();++i){
        if(!std::isfinite(scales[i])||scales[i]<=0.)throw std::invalid_argument("invalid observation scale");
        const long double d=(static_cast<long double>(predicted.values[i])-observed.values[i])/scales[i];sum+=d*d;
    }
    const double v=static_cast<double>(sum);
    if(!std::isfinite(v))throw std::overflow_error("cardio squared error overflow");
    return v;
}
} // namespace eonopt
