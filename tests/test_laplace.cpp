#include "eonopt/laplace.hpp"
#include <iostream>
using namespace eonopt;
namespace {
void gate(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
template<class F> void rejected(F f){bool fail=false;try{f();}catch(const std::exception&){fail=true;}gate(fail,"expected rejection");}
}
int main(){
    try{
        Model H=[](const Vector& x){return Vector{4*x[0]+x[1],x[0]+3*x[1]};};
        PrecisionOptions o;o.diagonal={4,3};
        auto a=laplace_variance(H,{2,-1},o);
        // H^-1 = (1/11) [[3,-1],[-1,4]].
        gate(a.solve.converged&&a.solve.actions==a.solve.iterations+1&&a.solve.residual_norm<1e-10,"true residual audit");
        gate(std::abs(a.solve.solution[0]-7./11)<1e-12&&std::abs(a.solve.solution[1]+6./11)<1e-12,"analytic precision solve");
        gate(std::abs(a.variance-20./11)<1e-12,"analytic functional variance");
        auto diag=laplace_diagonal(H,2,4096,20261213,o);
        for(std::size_t i=0;i<2;++i){double exact=(i==0?3.:4.)/11.;gate(std::abs(diag.estimate[i]-exact)<5*diag.sampling_standard_error[i],"correlated inverse diagonal");}
        gate(diag.probes==4096&&diag.actions==4096*3&&diag.max_residual_norm<1e-10,"probe accounting");
        const std::size_t n=64;Vector d(n);for(std::size_t i=0;i<n;++i)d[i]=std::pow(10.,-4.+8.*i/(n-1));
        Model diagonal=[&](const Vector& x){Vector y(n);for(std::size_t i=0;i<n;++i)y[i]=d[i]*x[i];return y;};
        o.diagonal=d;auto exact=laplace_diagonal(diagonal,n,8,7,o);
        for(std::size_t i=0;i<n;++i)gate(std::abs(exact.estimate[i]*d[i]-1)<1e-12&&exact.sampling_standard_error[i]==0.,"scaled diagonal covariance");
        gate(exact.actions==16,"diagonal preconditioning action count");
        auto zero=laplace_variance(diagonal,Vector(n),o);gate(zero.variance==0&&zero.solve.actions==0,"zero RHS");
        o.diagonal.clear();o.max_iterations=1;
        auto limited=solve_precision(H,{2,-1},o);gate(!limited.converged&&limited.actions==2,"iteration limit and true residual");
        rejected([&]{laplace_variance(H,{2,-1},o);});
        rejected([&]{laplace_diagonal(H,2,4,7,o);});
        rejected([&]{solve_precision([](const Vector& x){return Vector{-x[0],-x[1]};},{1,1});});
        rejected([&]{solve_precision([](const Vector&){return Vector{1};},{1,1});});
        rejected([&]{solve_precision([](const Vector&){return Vector{1,std::numeric_limits<double>::quiet_NaN()};},{1,1});});
        o.diagonal={1,0};rejected([&]{solve_precision(H,{1,1},o);});
        std::cout<<"LAPLACE_PRECISION PASS: correlated and scaled covariance, probe accounting, residual and failure gates\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    return 0;
}
