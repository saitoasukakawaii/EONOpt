#pragma once
#include "eonopt/joint_least_squares.hpp"
#include <numeric>

namespace eonopt {
// Small dense reference diagnostic in the declared optimizer coordinates.
// Rank is assessed from pivoted QR of the data Jacobian, never from J^T J.
// The covariance uses independently supplied diagonal prior precision; it
// is a local Gauss-Newton Gaussian approximation, not a bounded posterior.
struct InformationOptions {
    double rank_relative_tolerance=1e-8,inverse_tolerance=1e-7;
};
struct InformationRank {
    std::size_t rank=0;
    std::vector<std::size_t> permutation;
    Vector relative_pivots;
};
enum class CovarianceStatus { available, rank_deficient, active_bound, numerical_failure };
struct LocalInformation {
    InformationRank data_rank,augmented_rank;
    CovarianceStatus status=CovarianceStatus::rank_deficient;
    Matrix covariance,physical_covariance,correlation;
    Vector standard_deviation,physical_standard_deviation;
    double inverse_error=0.;
};
namespace information_detail {
using LVector=std::vector<long double>;
using LMatrix=std::vector<LVector>;
struct QR {
    InformationRank diagnostic;
    LMatrix r;
    long double scale=0.;
};
inline QR factor(const Matrix& rows,std::size_t n,double tolerance){
    QR out;out.diagnostic.permutation.resize(n);
    std::iota(out.diagnostic.permutation.begin(),out.diagnostic.permutation.end(),std::size_t{0});
    for(const auto& row:rows)for(double x:row)out.scale=std::max(out.scale,std::abs(static_cast<long double>(x)));
    if(out.scale==0.)return out;
    const auto m=rows.size();
    LMatrix a(m,LVector(n));
    for(std::size_t i=0;i<m;++i)for(std::size_t j=0;j<n;++j)a[i][j]=rows[i][j]/out.scale;
    long double first=0.;
    // Recompute trailing column norms at each pivot. Householder reflections
    // avoid the loss of orthogonality of classical Gram-Schmidt.
    for(std::size_t k=0;k<std::min(m,n);++k){
        std::size_t best=k;long double largest=0.;
        for(std::size_t j=k;j<n;++j){
            long double norm=0.;for(std::size_t i=k;i<m;++i)norm=std::hypot(norm,a[i][j]);
            if(norm>largest){largest=norm;best=j;}
        }
        if(k==0)first=largest;
        if(first==0.)break;
        out.diagnostic.relative_pivots.push_back(static_cast<double>(largest/first));
        if(largest<=static_cast<long double>(tolerance)*first)break;
        if(best!=k){
            for(auto& row:a)std::swap(row[k],row[best]);
            std::swap(out.diagnostic.permutation[k],out.diagnostic.permutation[best]);
        }
        const long double alpha=-std::copysign(largest,a[k][k]);
        LVector v(m-k);for(std::size_t i=k;i<m;++i)v[i-k]=a[i][k];v[0]-=alpha;
        long double norm=0.;for(auto x:v)norm=std::hypot(norm,x);
        if(!(norm>0.)||!std::isfinite(norm))throw std::domain_error("Invalid QR reflector");
        for(auto& x:v)x/=norm;
        for(std::size_t j=k+1;j<n;++j){
            long double dot=0.;for(std::size_t i=k;i<m;++i)dot+=v[i-k]*a[i][j];
            for(std::size_t i=k;i<m;++i)a[i][j]-=2.*v[i-k]*dot;
        }
        a[k][k]=alpha;for(std::size_t i=k+1;i<m;++i)a[i][k]=0.;
        ++out.diagnostic.rank;
    }
    if(out.diagnostic.rank==n){
        out.r.assign(n,LVector(n));
        for(std::size_t i=0;i<n;++i)for(std::size_t j=i;j<n;++j)out.r[i][j]=a[i][j];
    }
    return out;
}
inline double checked(long double x){
    const double d=static_cast<double>(x);
    if(!std::isfinite(d)||(x!=0.&&d==0.))throw std::domain_error("Unrepresentable covariance statistic");
    return d;
}
inline LMatrix normalized_covariance(const QR& qr){
    const auto n=qr.r.size();LMatrix inv(n,LVector(n)),cov(n,LVector(n));
    for(std::size_t j=0;j<n;++j)for(std::size_t i=n;i-->0;){
        long double rhs=i==j?1.:0.;for(std::size_t k=i+1;k<n;++k)rhs-=qr.r[i][k]*inv[k][j];
        inv[i][j]=rhs/qr.r[i][i];
        if(!std::isfinite(inv[i][j]))throw std::domain_error("Nonfinite triangular inverse");
    }
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<=i;++j){
        long double dot=0.;for(std::size_t k=0;k<n;++k)dot+=inv[i][k]*inv[j][k];
        if(!std::isfinite(dot))throw std::domain_error("Nonfinite covariance");
        const auto a=qr.diagnostic.permutation[i],b=qr.diagnostic.permutation[j];
        cov[a][b]=cov[b][a]=dot;
    }
    return cov;
}
// Verify the inverse in the original column order using the augmented
// rows, rather than reconstructing the precision from the QR factors.
inline double inverse_error(const Matrix& rows,const LMatrix& c,long double scale){
    const auto n=c.size();LMatrix h(n,LVector(n));
    for(const auto& row:rows)for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<=i;++j)
        h[i][j]+=(row[i]/scale)*(row[j]/scale);
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<i;++j)h[j][i]=h[i][j];
    long double error=0.;
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j){
        long double v=i==j?-1.:0.;for(std::size_t k=0;k<n;++k)v+=h[i][k]*c[k][j];
        if(!std::isfinite(v))throw std::domain_error("Nonfinite inverse residual");
        error=std::max(error,std::abs(v));
    }
    return checked(error);
}
} // namespace information_detail

// Diagonal prior entries are precision, not standard deviations. Empty
// prior means zero prior. Optional positive physical_per_unit factors give
// the delta-method physical covariance. Active bounds withhold covariance.
// The caller must use a training-only Jacobian at the intended point.
inline LocalInformation local_information(const Matrix& jacobian,const Vector& prior={},
        const Vector& physical_per_unit={},const std::vector<bool>& active={},
        const InformationOptions& options={}){
    using trust_detail::require;
    using namespace information_detail;
    require(!jacobian.empty()&&!jacobian.front().empty(),"Empty information Jacobian");
    const auto n=jacobian.front().size(),m=jacobian.size();
    require(n<=64&&m<=1000000/n&&std::isfinite(options.rank_relative_tolerance)&&
            options.rank_relative_tolerance>=1e-12&&options.rank_relative_tolerance<=1e-2&&
            std::isfinite(options.inverse_tolerance)&&options.inverse_tolerance>0.&&options.inverse_tolerance<=1e-4,
            "Invalid information dimensions or tolerances");
    for(const auto& row:jacobian)trust_detail::check(row,n);
    if(!prior.empty()){trust_detail::check(prior,n);for(double p:prior)require(p>=0.,"Negative prior precision");}
    if(!physical_per_unit.empty()){
        trust_detail::check(physical_per_unit,n);for(double s:physical_per_unit)require(s>0.,"Invalid physical scale");
    }
    require(active.empty()||active.size()==n,"Invalid active bound mask");
    LocalInformation out;
    const auto data=factor(jacobian,n,options.rank_relative_tolerance);
    out.data_rank=data.diagnostic;
    Matrix augmented=jacobian;
    if(!prior.empty())for(std::size_t i=0;i<n;++i)if(prior[i]>0.){
        Vector row(n);row[i]=std::sqrt(prior[i]);augmented.push_back(std::move(row));
    }
    const auto qr=factor(augmented,n,options.rank_relative_tolerance);
    out.augmented_rank=qr.diagnostic;
    if(std::any_of(active.begin(),active.end(),[](bool b){return b;})){
        out.status=CovarianceStatus::active_bound;return out;
    }
    if(qr.diagnostic.rank!=n)return out;
    try{
        const auto c=normalized_covariance(qr);
        out.inverse_error=inverse_error(augmented,c,qr.scale);
        if(out.inverse_error>options.inverse_tolerance){out.status=CovarianceStatus::numerical_failure;return out;}
        Matrix covariance(n,Vector(n)),correlation(n,Vector(n)),physical;
        Vector sd(n),physical_sd;
        for(std::size_t i=0;i<n;++i){
            if(!(c[i][i]>0.))throw std::domain_error("Nonpositive covariance diagonal");
            sd[i]=checked(std::sqrt(c[i][i])/qr.scale);
            for(std::size_t j=0;j<n;++j)covariance[i][j]=checked((c[i][j]/qr.scale)/qr.scale);
        }
        // Audit the actual binary64 covariance to be published, not only
        // the higher-precision triangular solve before rounding.
        LMatrix rounded(n,LVector(n));
        for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j)
            rounded[i][j]=(static_cast<long double>(covariance[i][j])*qr.scale)*qr.scale;
        out.inverse_error=std::max(out.inverse_error,inverse_error(augmented,rounded,qr.scale));
        if(out.inverse_error>options.inverse_tolerance){out.status=CovarianceStatus::numerical_failure;return out;}
        for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j){
            const long double v=(c[i][j]/std::sqrt(c[i][i]))/std::sqrt(c[j][j]);
            if(std::abs(v)>1.+options.inverse_tolerance)throw std::domain_error("Invalid correlation");
            correlation[i][j]=checked(v);
        }
        if(!physical_per_unit.empty()){
            physical.assign(n,Vector(n));physical_sd.resize(n);
            for(std::size_t i=0;i<n;++i){
                physical_sd[i]=checked(static_cast<long double>(sd[i])*physical_per_unit[i]);
                for(std::size_t j=0;j<n;++j)physical[i][j]=checked(
                    static_cast<long double>(covariance[i][j])*physical_per_unit[i]*physical_per_unit[j]);
            }
        }
        // Only publish covariance after all numerical and representation gates.
        out.covariance=std::move(covariance);out.correlation=std::move(correlation);
        out.standard_deviation=std::move(sd);out.physical_covariance=std::move(physical);
        out.physical_standard_deviation=std::move(physical_sd);out.status=CovarianceStatus::available;
    }catch(const std::domain_error&){out.status=CovarianceStatus::numerical_failure;}
    return out;
}

// Materialize at most 64 columns for this diagnostic only. No model calls:
// every Jv uses an already evaluated joint snapshot. The caller must pass the
// training snapshot; this API does not infer the role from an unlabeled map.
inline LocalInformation joint_information(const JointLinearization& linearization,
        const Vector& prior={},const Vector& physical_per_unit={},const std::vector<bool>& active={},
        const InformationOptions& options={}){
    const auto n=linearization.dimension(),m=linearization.rows();
    trust_detail::require(n>0&&n<=64&&m>0&&m<=1000000/n,"Joint information size limit");
    Matrix j(m,Vector(n));
    for(std::size_t k=0;k<n;++k){
        Vector v(n);v[k]=1.;const auto column=linearization.apply(v);
        for(std::size_t i=0;i<m;++i)j[i][k]=column[i];
    }
    return local_information(j,prior,physical_per_unit,active,options);
}
} // namespace eonopt
