#pragma once
#include "eonopt/advanced.hpp"
namespace eonopt {
// R_k(u_k,u_{k-1},...,u_{k-m},p)=0, J=sum J_k(u_k,p).
// State zero includes the full initialized history/state (e.g. rates).
// State dimensions may vary with step; lag_blocks[l-1]=dR_k/du_{k-l}.
// The caller provides solves of the actual current-step tangent and transpose.
struct HistoryStep {
    std::vector<Matrix> lag_blocks;
    Matrix parameter_jacobian;
    Vector objective_state,objective_parameter;
    LinearSolve solve,solve_transpose;
};
struct HistoryInitial {Matrix state_parameter;Vector objective_state,objective_parameter;};
namespace history_detail {
inline void shape(const Matrix& a,std::size_t n,std::size_t d){ensure(a.size()==n,"history matrix rows");for(const auto& r:a){ensure(r.size()==d,"history matrix columns");require_finite(r);}}
inline void vector_shape(const Vector& x,std::size_t n){ensure(x.size()==n,"history vector dimension");require_finite(x);}
inline void add_transpose(Vector& y,const Matrix& a,const Vector& x,double factor){
    shape(a,x.size(),y.size());for(std::size_t i=0;i<a.size();++i)for(std::size_t j=0;j<y.size();++j)y[j]+=factor*a[i][j]*x[i];require_finite(y);
}
inline void validate(const HistoryInitial& initial,const std::vector<HistoryStep>& steps){
    const auto d=initial.objective_parameter.size();ensure(d>0&&!initial.objective_state.empty()&&!steps.empty(),"empty history");
    shape(initial.state_parameter,initial.objective_state.size(),d);require_finite(initial.objective_state);require_finite(initial.objective_parameter);
    for(std::size_t i=0;i<steps.size();++i){
        const auto& s=steps[i];auto n=s.objective_state.size();ensure(n>0&&s.lag_blocks.size()<=i+1,"invalid lag depth");
        require_finite(s.objective_state);vector_shape(s.objective_parameter,d);shape(s.parameter_jacobian,n,d);
        for(std::size_t l=1;l<=s.lag_blocks.size();++l)shape(s.lag_blocks[l-1],n,l==i+1?initial.objective_state.size():steps[i-l].objective_state.size());
    }
}
}
inline Vector history_tangent(const HistoryInitial& initial,const std::vector<HistoryStep>& steps){
    using namespace history_detail;validate(initial,steps);Vector g=initial.objective_parameter;
    std::vector<Matrix> sensitivities{initial.state_parameter};add_transpose(g,initial.state_parameter,initial.objective_state,1);
    for(std::size_t k=1;k<=steps.size();++k){
        const auto& s=steps[k-1];ensure(bool(s.solve),"missing history tangent solver");auto rp=s.parameter_jacobian;
        for(std::size_t l=1;l<=s.lag_blocks.size();++l){const auto& b=s.lag_blocks[l-1];const auto& past=sensitivities[k-l];
            for(std::size_t i=0;i<rp.size();++i)for(std::size_t j=0;j<g.size();++j)for(std::size_t a=0;a<past.size();++a)rp[i][j]+=b[i][a]*past[a][j];}
        sensitivities.push_back(tangent_columns(rp,s.solve));for(std::size_t j=0;j<g.size();++j)g[j]+=s.objective_parameter[j];
        add_transpose(g,sensitivities.back(),s.objective_state,1);
    }return g;
}
inline Vector history_adjoint(const HistoryInitial& initial,const std::vector<HistoryStep>& steps){
    using namespace history_detail;validate(initial,steps);Vector g=initial.objective_parameter;
    std::vector<Vector> rhs{initial.objective_state};for(const auto& s:steps)rhs.push_back(s.objective_state);
    for(std::size_t k=steps.size();k>0;--k){const auto& s=steps[k-1];ensure(bool(s.solve_transpose),"missing history transpose solver");
        auto lambda=s.solve_transpose(rhs[k]);vector_shape(lambda,rhs[k].size());
        for(std::size_t j=0;j<g.size();++j)g[j]+=s.objective_parameter[j];
        add_transpose(g,s.parameter_jacobian,lambda,-1);
        for(std::size_t l=1;l<=s.lag_blocks.size();++l)add_transpose(rhs[k-l],s.lag_blocks[l-1],lambda,-1);
    }add_transpose(g,initial.state_parameter,rhs.front(),1);return g;
}
// Variable-step BDF2 coefficients in derivative form; first step is BE.
struct BdfCoefficients {double current,previous,older;};
inline BdfCoefficients bdf_coefficients(double h,double previous_h){
    require_finite({h,previous_h});ensure(h>0&&previous_h>=0,"invalid BDF step");
    if(previous_h==0)return {1/h,-1/h,0};
    double r=h/previous_h;ensure(r<=2*(1+8*std::numeric_limits<double>::epsilon()),"BDF2 step ratio exceeds two");
    return {(1+2*r)/(h*(1+r)),-(1+r)/h,r*r/(h*(1+r))};
}
// Generalized-alpha first-order rate map with new-time weights; second-order
// FSI wall displacement requires augmented displacement/velocity/acceleration.
// Coefficients below act on (endpoint state, previous state, previous rate).
struct AlphaRateMap {double rate_new,rate_old,rate_history,stage_new,stage_old,stage_history;};
inline AlphaRateMap alpha_rate_map(double h,double alpha_m,double gamma){
    require_finite({h,alpha_m,gamma});ensure(h>0&&alpha_m>0&&gamma>0,"invalid alpha rate coefficients");
    double a=1/(gamma*h),b=-(1-gamma)/gamma;
    return {a,-a,b,alpha_m*a,-alpha_m*a,1-alpha_m+alpha_m*b};
}
// New-time-weight generalized-alpha wall map. Input order d_n,v_n,a_n,v_f;
// outputs d_f,d_(n+1),v_(n+1),a_(n+1),a_m. Coefficients are
// fixed for an accepted step; time-schedule derivatives are not included.
inline Matrix alpha_wall_jacobian(double h,double am,double af,double gamma,double beta){
    require_finite({h,am,af,gamma,beta});ensure(h>0&&am>0&&af>0&&gamma>0&&beta>0,"invalid wall alpha coefficients");
    const double dv=h*(af-beta/gamma),da=af*h*h*(.5-beta/gamma),sv=beta*h/gamma;
    return {{1,dv,da,sv},{1,dv/af,da/af,sv/af},{0,1-1/af,0,1/af},
        {0,-1/(af*gamma*h),-(1-gamma)/gamma,1/(af*gamma*h)},
        {0,-am/(af*gamma*h),1-am/gamma,am/(af*gamma*h)}};
}
}
