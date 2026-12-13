#pragma once
#include "eonopt/advanced.hpp"
#include <random>
#include <numeric>

namespace eonopt {
namespace inference_detail {
inline void unit_point(const Vector& x,std::size_t d) {
    ensure(x.size()==d,"unit point dimension");require_finite(x);
    for(double v:x)ensure(v>=0&&v<=1,"unit coordinate required");
}
inline Matrix cholesky(const Matrix& a) {
    const auto n=a.size();ensure(n>0,"empty covariance");
    Matrix l(n,Vector(n));
    for(const auto& r:a){ensure(r.size()==n,"matrix dimension");require_finite(r);}
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<=i;++j){
        double z=a[i][j];
        for(std::size_t k=0;k<j;++k)z-=l[i][k]*l[j][k];
        if(i==j){ensure(z>0&&std::isfinite(z),"covariance not positive definite");l[i][j]=std::sqrt(z);}
        else l[i][j]=z/l[j][j];
    }
    return l;
}
inline Vector lower_solve(const Matrix& l,Vector b) {
    for(std::size_t i=0;i<b.size();++i){for(std::size_t j=0;j<i;++j)b[i]-=l[i][j]*b[j];b[i]/=l[i][i];}
    require_finite(b);return b;
}
inline Vector upper_solve(const Matrix& l,Vector b) {
    for(std::size_t i=b.size();i-->0;){for(std::size_t j=i+1;j<b.size();++j)b[i]-=l[j][i]*b[j];b[i]/=l[i][i];}
    require_finite(b);return b;
}
}
struct GPPrediction { double mean, variance; };
// Fixed-hyperparameter squared-exponential GP on normalized coordinates.
// Predict latent variance (not observation noise). Positive nugget is mandatory.
class GaussianProcess {
    Matrix x_,l_;Vector alpha_,length_;double variance_,noise_,mean_;
    double kernel(const Vector& a,const Vector& b) const {
        double r=0;for(std::size_t i=0;i<a.size();++i){double z=(a[i]-b[i])/length_[i];r+=z*z;}
        return variance_*std::exp(-.5*r);
    }
public:
    GaussianProcess(Matrix x,Vector y,Vector length,double variance=1,double noise_variance=1e-8,double mean=0):
       x_(std::move(x)),length_(std::move(length)),variance_(variance),noise_(noise_variance),mean_(mean) {
        ensure(!x_.empty()&&!length_.empty()&&x_.size()==y.size(),"GP training dimensions");
        require_finite(y);require_finite(length_);require_finite({variance_,noise_,mean_});
        ensure(variance_>0&&noise_>0,"positive GP variance and nugget required");
        for(double l:length_)ensure(l>0,"positive GP length required");
        for(const auto& a:x_)inference_detail::unit_point(a,length_.size());
        Matrix k(x_.size(),Vector(x_.size()));
        for(std::size_t i=0;i<x_.size();++i){y[i]-=mean_;for(std::size_t j=0;j<=i;++j)k[i][j]=k[j][i]=kernel(x_[i],x_[j]);k[i][i]+=noise_;}
        l_=inference_detail::cholesky(k);alpha_=inference_detail::upper_solve(l_,inference_detail::lower_solve(l_,y));
    }
    GPPrediction predict(const Vector& x)const {
        inference_detail::unit_point(x,length_.size());Vector k;for(const auto& p:x_)k.push_back(kernel(p,x));
        auto v=inference_detail::lower_solve(l_,k);double s=variance_-dot(v,v);
        ensure(s>=-1e-9*variance_,"negative GP posterior variance");
        return {mean_+dot(k,alpha_),std::max(0.,s)};
    }
};
inline double expected_improvement(const GPPrediction& p,double best,double exploration=0) {
    require_finite({p.mean,p.variance,best,exploration});ensure(p.variance>=0&&exploration>=0,"invalid acquisition");
    const double delta=best-p.mean-exploration;
    if(p.variance==0)return std::max(0.,delta);
    double sd=std::sqrt(p.variance),z=delta/sd;
    return std::max(0.,delta*.5*std::erfc(-z/std::sqrt(2.))+sd*std::exp(-.5*z*z)/std::sqrt(2.*std::acos(-1.)));
}
inline std::size_t select_ei(const GaussianProcess& gp,const Matrix& candidates,double best,double exploration=0) {
    ensure(!candidates.empty(),"empty candidate set");std::size_t index=0;double score=-1;
    for(std::size_t i=0;i<candidates.size();++i){double v=expected_improvement(gp.predict(candidates[i]),best,exploration);if(v>score){score=v;index=i;}}
    return index;
}
struct AdaptiveGPResult { Matrix points; Vector responses; std::size_t best_index, evaluations; };
// Sequential Bayesian optimization over a finite unit-coordinate candidate
// set. Every chosen point is evaluated by the supplied model exactly once;
// no pseudo-observation or surrogate prediction is published as a model value.
inline AdaptiveGPResult adaptive_gp_search(const ScalarModel& model,const Matrix& initial,
                                           const Matrix& candidates,const Vector& length,
                                           std::size_t budget,double variance=1,double noise_variance=1e-8,
                                           double exploration=0) {
    ensure(bool(model)&&!initial.empty()&&!length.empty()&&budget>=initial.size(),"invalid adaptive GP setup");
    AdaptiveGPResult out{{},{},0,0};Matrix pool;
    for(const auto& x:initial){inference_detail::unit_point(x,length.size());ensure(std::find(out.points.begin(),out.points.end(),x)==out.points.end(),"duplicate initial GP point");out.points.push_back(x);}
    for(const auto& x:candidates){inference_detail::unit_point(x,length.size());if(std::find(out.points.begin(),out.points.end(),x)==out.points.end()&&std::find(pool.begin(),pool.end(),x)==pool.end())pool.push_back(x);}
    auto evaluate=[&](const Vector& x){double v=model(x);require_finite({v});out.responses.push_back(v);++out.evaluations;if(v<out.responses[out.best_index])out.best_index=out.responses.size()-1;};
    for(const auto& x:out.points)evaluate(x);
    while(out.evaluations<budget&&!pool.empty()){
        GaussianProcess gp(out.points,out.responses,length,variance,noise_variance);
        auto i=select_ei(gp,pool,out.responses[out.best_index],exploration);
        out.points.push_back(pool[i]);pool.erase(pool.begin()+i);evaluate(out.points.back());
    }
    return out;
}
// Random-walk Metropolis in unit coordinates. The target is a log density
// with respect to unit-coordinate measure, so callers must include the
// physical-to-unit Jacobian if their prior is specified in physical space.
struct Chain { Matrix samples; std::size_t proposed, accepted, target_evaluations; };
inline Chain metropolis(const ScalarModel& log_density,const Vector& initial,const Vector& proposal_sd,
                        std::size_t draws,std::size_t burn,std::uint64_t seed) {
    ensure(bool(log_density)&&!initial.empty()&&proposal_sd.size()==initial.size()&&draws>0&&burn<=std::numeric_limits<std::size_t>::max()-draws,"invalid MCMC inputs");
    inference_detail::unit_point(initial,initial.size());require_finite(proposal_sd);
    for(double s:proposal_sd)ensure(s>0,"proposal scale");
    std::mt19937_64 gen(seed);std::normal_distribution<double> normal;std::uniform_real_distribution<double> uniform(0,1);
    auto x=initial;double lp=log_density(x);ensure(std::isfinite(lp),"initial log density must be finite");
    Chain out{{},draws+burn,0,1};out.samples.reserve(draws);
    for(std::size_t k=0;k<out.proposed;++k){
        auto y=x;bool inside=true;for(std::size_t j=0;j<x.size();++j){y[j]+=proposal_sd[j]*normal(gen);inside&=y[j]>=0&&y[j]<=1;}
        if(inside){double l=log_density(y);++out.target_evaluations;ensure(!std::isnan(l)&&l!=std::numeric_limits<double>::infinity(),"invalid log density");
            if(std::log(uniform(gen))<l-lp){x=std::move(y);lp=l;++out.accepted;}
        }
        if(k>=burn)out.samples.push_back(x);
    }
    return out;
}
struct ChainDiagnostics { Vector split_rhat, approximate_ess; };
// Classical split R-hat and initial-positive paired autocorrelation ESS.
// Not rank-normalized or tail ESS: use additional diagnostics for skewed targets.
inline ChainDiagnostics diagnose_chains(const std::vector<Chain>& chains,std::size_t max_lag=1000) {
    ensure(chains.size()>=2&&chains.front().samples.size()>=8&&max_lag>0,"at least two sufficiently long chains required");
    const auto original=chains.front().samples.size(),n=original/2,d=chains.front().samples.front().size(),m=2*chains.size();
    ensure(d>0,"empty MCMC draw");
    for(const auto& chain:chains){ensure(chain.samples.size()==original,"unequal chain lengths");for(const auto& x:chain.samples){ensure(x.size()==d,"chain dimension");require_finite(x);}}
    ChainDiagnostics result{Vector(d),Vector(d)};
    for(std::size_t j=0;j<d;++j){
        Matrix values;for(const auto& c:chains)for(std::size_t offset:{std::size_t(0),original-n}){Vector x;for(std::size_t k=0;k<n;++k)x.push_back(c.samples[offset+k][j]);values.push_back(std::move(x));}
        Vector means(m);double W=0;
        for(std::size_t i=0;i<m;++i){means[i]=std::accumulate(values[i].begin(),values[i].end(),0.)/n;for(double& x:values[i]){x-=means[i];W+=x*x/(m*(n-1));}}
        double mean=std::accumulate(means.begin(),means.end(),0.)/m,B=0;for(double x:means)B+=n*(x-mean)*(x-mean)/(m-1);
        double var=(n-1.)/n*W+B/n;
        ensure(std::isfinite(var)&&std::isfinite(W),"diagnostic overflow");
        if(W==0||var<=0){result.split_rhat[j]=std::numeric_limits<double>::infinity();result.approximate_ess[j]=0;continue;}
        result.split_rhat[j]=std::sqrt(var/W);
        auto rho=[&](std::size_t lag){double gamma=0;for(const auto& x:values)for(std::size_t k=0;k<n-lag;++k)gamma+=x[k]*x[k+lag]/(m*n);return 1-(W-gamma)/var;};
        double tau=-1,previous=std::numeric_limits<double>::infinity();
        for(std::size_t k=0;k+1<n&&k+1<=max_lag;k+=2){double pair=(k==0?1:rho(k))+rho(k+1);if(pair<=0)break;pair=std::min(pair,previous);tau+=2*pair;previous=pair;}
        result.approximate_ess[j]=m*double(n)/std::max(1.,tau);
    }
    return result;
}
inline double unit_log_jacobian(const ParameterSpace& space,const Vector& unit) {
    double v=0;for(double d:space.physical_per_unit(unit)){ensure(d>0&&std::isfinite(d),"parameter transform derivative");v+=std::log(d);}return v;
}
inline double gaussian_log_likelihood(const Vector& prediction,const Vector& observed,const Vector& sigma) {
    ensure(prediction.size()==observed.size()&&observed.size()==sigma.size()&&!sigma.empty(),"likelihood dimensions");require_finite(prediction);require_finite(observed);require_finite(sigma);
    double v=0;for(std::size_t i=0;i<sigma.size();++i){ensure(sigma[i]>0,"positive observation sigma required");double z=(prediction[i]-observed[i])/sigma[i];v-=.5*z*z+std::log(sigma[i])+0.5*std::log(2*std::acos(-1.));}
    ensure(std::isfinite(v),"nonfinite likelihood");return v;
}
// Fisher information for independent Gaussian measurement errors; input J
// is an observation Jacobian in explicitly chosen physical or unit coordinates.
inline Matrix fisher_information(const Matrix& j,const Vector& sigma) {
    ensure(!j.empty()&&!j.front().empty()&&j.size()==sigma.size(),"Fisher dimensions");require_finite(sigma);
    const auto n=j.front().size();Matrix f(n,Vector(n));
    for(std::size_t k=0;k<j.size();++k){ensure(j[k].size()==n&&sigma[k]>0,"Fisher row or sigma");require_finite(j[k]);
        for(std::size_t a=0;a<n;++a)for(std::size_t b=0;b<=a;++b)f[a][b]+=(j[k][a]/sigma[k])*(j[k][b]/sigma[k]);}
    for(std::size_t a=0;a<n;++a){for(std::size_t b=0;b<a;++b)f[b][a]=f[a][b];require_finite(f[a]);}return f;
}
struct Identifiability { Vector eigenvalues; Matrix eigenvectors; std::size_t rank; double condition; };
// Symmetric Jacobi eigensolver for small parameter spaces, no external dependency.
inline Identifiability identify(const Matrix& f,double relative_tolerance=1e-9) {
    const auto n=f.size();ensure(n>0&&n<=256&&relative_tolerance>0&&relative_tolerance<1,"invalid rank tolerance or dimension");
    Matrix a=f,v(n,Vector(n));double scale=0;
    for(std::size_t i=0;i<n;++i){ensure(a[i].size()==n,"Fisher square");require_finite(a[i]);v[i][i]=1;for(double z:a[i])scale=std::max(scale,std::abs(z));}
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<i;++j)ensure(std::abs(a[i][j]-a[j][i])<=1e-12*scale,"Fisher symmetry");
    if(scale>0){for(auto& row:a)for(double& z:row)z/=scale;}
    bool converged=false;
    for(std::size_t iter=0;iter<80*n*n;++iter){
        std::size_t p=0,q=0;double max=0;for(std::size_t i=0;i<n;++i)for(std::size_t j=i+1;j<n;++j)if(std::abs(a[i][j])>max){max=std::abs(a[i][j]);p=i;q=j;}
        if(max<=1e-14){converged=true;break;}
        double theta=.5*std::atan2(2*a[p][q],a[q][q]-a[p][p]),c=std::cos(theta),s=std::sin(theta);
        double pp=a[p][p],qq=a[q][q],pq=a[p][q];
        for(std::size_t i=0;i<n;++i)if(i!=p&&i!=q){double ip=a[i][p],iq=a[i][q];a[i][p]=a[p][i]=c*ip-s*iq;a[i][q]=a[q][i]=s*ip+c*iq;}
        a[p][p]=c*c*pp-2*s*c*pq+s*s*qq;a[q][q]=s*s*pp+2*s*c*pq+c*c*qq;a[p][q]=a[q][p]=0;
        for(std::size_t i=0;i<n;++i){double ip=v[i][p],iq=v[i][q];v[i][p]=c*ip-s*iq;v[i][q]=s*ip+c*iq;}
    }
    ensure(converged,"Fisher eigen iteration limit");std::vector<std::size_t> order(n);std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](auto i,auto j){return a[i][i]>a[j][j];});
    Identifiability out{Vector(n),Matrix(n,Vector(n)),0,std::numeric_limits<double>::infinity()};
    for(std::size_t k=0;k<n;++k){double z=a[order[k]][order[k]];ensure(z>=-1e-10,"Fisher matrix not PSD");out.eigenvalues[k]=std::max(0.,z)*scale;
        for(std::size_t i=0;i<n;++i)out.eigenvectors[i][k]=v[i][order[k]];
        if(z>relative_tolerance*std::max(0.,a[order[0]][order[0]]))++out.rank;}
    if(out.rank==n&&out.eigenvalues.back()>0)out.condition=out.eigenvalues.front()/out.eigenvalues.back();
    return out;
}
} // namespace eonopt
