#pragma once
#include "eonopt/core.hpp"
#include <algorithm>
#include <cmath>
#include <utility>

namespace eonopt {
inline void ensure(bool ok,const char* message) { if(!ok) throw std::invalid_argument(message); }
inline void require_finite(const Vector& x) { for(double v:x) ensure(std::isfinite(v),"nonfinite value"); }
inline double dot(const Vector& a,const Vector& b) {
    ensure(a.size()==b.size(),"dot dimension"); require_finite(a); require_finite(b);
    long double v=0; for(std::size_t i=0;i<a.size();++i) v+=static_cast<long double>(a[i])*b[i];
    double out=static_cast<double>(v); ensure(std::isfinite(out),"dot overflow"); return out;
}
struct UQMoments { double mean, variance, q05, q50, q95; };
inline UQMoments summarize(Vector y) {
    ensure(y.size()>=2,"at least two samples"); require_finite(y);
    long double m=0,v=0; std::size_t n=0;
    for(double a:y) { const auto d=a-m; m+=d/(++n); v+=d*(a-m); }
    std::sort(y.begin(),y.end());
    auto q=[&](double p){ double x=p*(y.size()-1); auto i=static_cast<std::size_t>(x); return static_cast<double>((1-(x-i))*static_cast<long double>(y[i])+(x-i)*static_cast<long double>(y[std::min(i+1,y.size()-1)])); };
    UQMoments out{double(m),double(v/(n-1)),q(.05),q(.5),q(.95)};
    require_finite({out.mean,out.variance,out.q05,out.q50,out.q95}); return out;
}
// Least-squares polynomial response surface on unit coordinates. Modified Gram-Schmidt
// with reorthogonalization; rank-deficient designs fail rather than hiding singularity.
class QuadraticSurrogate {
    std::size_t d_; Vector beta_;
    Vector basis(const Vector& x) const {
        ensure(x.size()==d_,"surrogate dimension"); require_finite(x);
        Vector b{1}; for(double z:x){ensure(z>=0&&z<=1,"unit coordinate required");b.push_back(z);}
        for(std::size_t i=0;i<d_;++i)for(std::size_t j=i;j<d_;++j)b.push_back(x[i]*x[j]);
        return b;
    }
public:
    QuadraticSurrogate(const Matrix& x,const Vector& y):d_(x.empty()?0:x.front().size()) {
        ensure(d_>0&&x.size()==y.size(),"invalid training data"); require_finite(y);
        const auto k=basis(x.front()).size(),n=x.size(); ensure(n>=k,"underdetermined surrogate");
        Matrix q(k,Vector(n)),r(k,Vector(k)); Vector rhs(k); beta_.resize(k);
        for(std::size_t i=0;i<n;++i){auto b=basis(x[i]);for(std::size_t j=0;j<k;++j)q[j][i]=b[j];}
        for(std::size_t j=0;j<k;++j){
            for(int pass=0;pass<2;++pass)for(std::size_t i=0;i<j;++i){double a=dot(q[i],q[j]);r[i][j]+=a;for(std::size_t l=0;l<n;++l)q[j][l]-=a*q[i][l];}
            r[j][j]=std::sqrt(dot(q[j],q[j]));ensure(r[j][j]>1e-12*std::sqrt(double(n)),"rank deficient design");
            for(double& a:q[j])a/=r[j][j];
            rhs[j]=dot(q[j],y);
        }
        for(std::size_t j=k;j-->0;){double z=rhs[j];for(std::size_t i=j+1;i<k;++i)z-=r[j][i]*beta_[i];beta_[j]=z/r[j][j];}
        require_finite(beta_);
    }
    double operator()(const Vector& x)const{return dot(beta_,basis(x));}
};
// All objective components are minimized; preserve ties and original row order.
inline std::vector<std::size_t> pareto_front(const Matrix& y) {
    ensure(!y.empty()&&!y.front().empty(),"empty objectives"); const auto m=y.front().size();
    for(const auto& v:y){ensure(v.size()==m,"objective dimension");require_finite(v);}
    std::vector<std::size_t> front;
    for(std::size_t i=0;i<y.size();++i){bool dominated=false;for(std::size_t j=0;j<y.size()&&!dominated;++j){bool all=true,strict=false;for(std::size_t k=0;k<m;++k){all&=y[j][k]<=y[i][k];strict|=y[j][k]<y[i][k];}dominated=all&&strict;}if(!dominated)front.push_back(i);}
    return front;
}
using ValueGradient=std::function<std::pair<double,Vector>(const Vector&)>; // physical coordinates
inline std::pair<double,Vector> unit_value_gradient(const ParameterSpace& s,const ValueGradient& f,const Vector& u) {
    auto out=f(s.denormalize(u)); ensure(std::isfinite(out.first)&&out.second.size()==s.size(),"invalid value/gradient");
    const auto dx=s.physical_per_unit(u);for(std::size_t j=0;j<dx.size();++j)out.second[j]*=dx[j];require_finite(out.second);return out;
}
using LinearSolve=std::function<Vector(const Vector&)>;
// At an already converged state: R_u S = -R_p, one column per parameter.
inline Matrix tangent_columns(const Matrix& Rp,const LinearSolve& solve) {
    ensure(!Rp.empty()&&!Rp.front().empty()&&bool(solve),"invalid tangent inputs");const auto n=Rp.size(),d=Rp.front().size();
    for(const auto& row:Rp){ensure(row.size()==d,"R_p dimension");require_finite(row);}
    Matrix S(n,Vector(d));for(std::size_t j=0;j<d;++j){Vector b(n);for(std::size_t i=0;i<n;++i)b[i]=-Rp[i][j];auto v=solve(b);ensure(v.size()==n,"tangent solve dimension");require_finite(v);for(std::size_t i=0;i<n;++i)S[i][j]=v[i];}return S;
}
// R_u^T lambda = J_u; dJ/dp = J_p - R_p^T lambda.
inline Vector adjoint_gradient(const Matrix& Rp,const Vector& Ju,Vector Jp,const LinearSolve& solve_transpose) {
    ensure(!Rp.empty()&&Rp.size()==Ju.size()&&!Jp.empty()&&bool(solve_transpose),"invalid adjoint inputs");require_finite(Ju);require_finite(Jp);
    auto l=solve_transpose(Ju);ensure(l.size()==Ju.size(),"adjoint solve dimension");require_finite(l);
    for(std::size_t i=0;i<Rp.size();++i){ensure(Rp[i].size()==Jp.size(),"R_p dimension");require_finite(Rp[i]);for(std::size_t j=0;j<Jp.size();++j)Jp[j]-=Rp[i][j]*l[i];}require_finite(Jp);return Jp;
}
struct TaylorRow { double step, zero_order, first_order; };
inline std::vector<TaylorRow> taylor_test(const ScalarModel& f,const Vector& x,const Vector& gradient,const Vector& direction,const Vector& steps) {
    ensure(x.size()==gradient.size()&&x.size()==direction.size()&&!x.empty()&&!steps.empty(),"Taylor dimensions");require_finite(x);const double base=f(x),slope=dot(gradient,direction);require_finite({base,slope});
    std::vector<TaylorRow> out;for(double h:steps){ensure(h>0&&std::isfinite(h),"Taylor step");auto z=x;for(std::size_t i=0;i<z.size();++i)z[i]+=h*direction[i];require_finite(z);double a=f(z)-base,b=a-h*slope;require_finite({a,b});out.push_back({h,std::abs(a),std::abs(b)});}return out;
}
} // namespace eonopt
