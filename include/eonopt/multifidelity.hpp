#pragma once
#include "eonopt/inference.hpp"
namespace eonopt {
// Two-level autoregressive surrogate y_H(x)=rho*y_L(x)+delta(x).
// Both kernels have caller-specified hyperparameters. Paired high points
// must have actual low responses. Predictive variance assumes independent
// low/discrepancy errors and does not include hyperparameter uncertainty.
class TwoLevelGP {
    GaussianProcess low_,delta_;double rho_;
    static Vector discrepancy(const Matrix& xl,const Vector& yl,const Matrix& xh,const Vector& yh,double rho){
        ensure(xl.size()==yl.size()&&xh.size()==yh.size()&&std::isfinite(rho),"multifidelity training dimensions");
        Vector d;for(std::size_t i=0;i<xh.size();++i){auto it=std::find(xl.begin(),xl.end(),xh[i]);ensure(it!=xl.end(),"high point must be paired with actual low evaluation");d.push_back(yh[i]-rho*yl[static_cast<std::size_t>(it-xl.begin())]);}require_finite(d);return d;
    }
public:
    TwoLevelGP(const Matrix& xl,const Vector& yl,const Matrix& xh,const Vector& yh,const Vector& low_length,
        const Vector& delta_length,double rho=1,double low_variance=1,double delta_variance=.1,double nugget=1e-9):
      low_(xl,yl,low_length,low_variance,nugget),delta_(xh,discrepancy(xl,yl,xh,yh,rho),delta_length,delta_variance,nugget),rho_(rho){}
    GPPrediction predict(const Vector& x)const{
        auto l=low_.predict(x),d=delta_.predict(x);GPPrediction out{rho_*l.mean+d.mean,rho_*rho_*l.variance+d.variance};require_finite({out.mean,out.variance});return out;
    }
};
struct MultiFidelityResult {Matrix low_points,high_points;Vector low_values,high_values;std::size_t best_high;double cost;};
// Screen a finite set at low fidelity, then select expensive evaluations by
// corrected EI. High predictions never masquerade as actual high responses.
// Budget is a declared cost unit (e.g. expected CPU-hours), not measured time.
inline MultiFidelityResult multifidelity_search(const ScalarModel& low,const ScalarModel& high,
    const Matrix& pool,const Matrix& initial_high,const Vector& low_length,const Vector& delta_length,
    double low_cost,double high_cost,double budget,double rho=1,double low_variance=1,double delta_variance=.1){
    require_finite({low_cost,high_cost,budget,rho});ensure(bool(low)&&bool(high)&&!pool.empty()&&!initial_high.empty()&&low_cost>0&&high_cost>0&&budget>0,"invalid multifidelity setup");
    MultiFidelityResult out{{},{},{},{},0,0};
    for(const auto& x:pool){inference_detail::unit_point(x,low_length.size());ensure(std::find(out.low_points.begin(),out.low_points.end(),x)==out.low_points.end(),"duplicate low candidate");out.low_points.push_back(x);}
    ensure(low_cost*pool.size()+high_cost*initial_high.size()<=budget+1e-12*budget,"insufficient multifidelity budget");
    for(const auto& x:initial_high){ensure(std::find(pool.begin(),pool.end(),x)!=pool.end()&&std::find(out.high_points.begin(),out.high_points.end(),x)==out.high_points.end(),"invalid high initial point");out.high_points.push_back(x);}
    // Validate budgets and point uniqueness before making model calls.
    auto initial=out.high_points;out.high_points.clear();
    for(const auto& x:out.low_points){double y=low(x);require_finite({y});out.low_values.push_back(y);out.cost+=low_cost;}
    auto evaluate=[&](const Vector& x){double y=high(x);require_finite({y});out.high_points.push_back(x);out.high_values.push_back(y);out.cost+=high_cost;if(y<out.high_values[out.best_high])out.best_high=out.high_values.size()-1;};
    for(const auto& x:initial)evaluate(x);
    while(out.cost+high_cost<=budget+1e-12*budget&&out.high_points.size()<pool.size()){
        TwoLevelGP gp(out.low_points,out.low_values,out.high_points,out.high_values,low_length,delta_length,rho,low_variance,delta_variance);
        std::size_t best=pool.size();double score=-1;
        for(std::size_t i=0;i<pool.size();++i)if(std::find(out.high_points.begin(),out.high_points.end(),pool[i])==out.high_points.end()){
            double ei=expected_improvement(gp.predict(pool[i]),out.high_values[out.best_high]);if(ei>score){score=ei;best=i;}}
        ensure(best<pool.size(),"empty high candidates");evaluate(pool[best]);
    }return out;
}
}
