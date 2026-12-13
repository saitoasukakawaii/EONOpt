#pragma once
#include "eonopt/advanced.hpp"

namespace eonopt {
// One converged discrete time step R_k(u_k,u_{k-1},p)=0.
// The caller owns the state trajectory and linear solver/checkpoint lifetimes.
// All derivatives are at the converged state in physical parameter coordinates.
struct TransientStep {
    Matrix previous_jacobian;  // dR_k/du_{k-1}
    Matrix parameter_jacobian; // dR_k/dp
    Vector objective_state;    // dJ_k/du_k
    Vector objective_parameter;// explicit dJ_k/dp
    LinearSolve solve;         // inverse dR_k/du_k
    LinearSolve solve_transpose;
};
struct InitialSensitivity {
    Matrix state_parameter;    // du_0/dp
    Vector objective_state;    // dJ_0/du_0
    Vector objective_parameter;// explicit dJ_0/dp
};
namespace transient_detail {
inline void check_matrix(const Matrix& a,std::size_t n,std::size_t d) {
    ensure(a.size()==n,"transient matrix row dimension");
    for(const auto& row:a){ensure(row.size()==d,"transient matrix column dimension");require_finite(row);}
}
inline void check_vector(const Vector& a,std::size_t n) {
    ensure(a.size()==n,"transient vector dimension");require_finite(a);
}
inline void check(const InitialSensitivity& initial,const std::vector<TransientStep>& steps) {
    const auto d=initial.objective_parameter.size(),n=initial.objective_state.size();
    ensure(n>0&&d>0&&!steps.empty(),"empty transient trajectory");
    check_matrix(initial.state_parameter,n,d);require_finite(initial.objective_state);require_finite(initial.objective_parameter);
    std::size_t previous=n;
    for(const auto& step:steps){
        const auto current=step.objective_state.size();ensure(current>0,"empty state");
        check_matrix(step.previous_jacobian,current,previous);
        check_matrix(step.parameter_jacobian,current,d);
        check_vector(step.objective_parameter,d);require_finite(step.objective_state);
        previous=current;
    }
}
inline void add_transpose_product(Vector& out,const Matrix& a,const Vector& v,double scale) {
    ensure(a.size()==v.size(),"transient transpose product dimension");
    for(std::size_t i=0;i<a.size();++i){ensure(a[i].size()==out.size(),"transient transpose product dimension");for(std::size_t j=0;j<out.size();++j)out[j]+=scale*a[i][j]*v[i];}
    require_finite(out);
}
}
inline Vector transient_adjoint_gradient(const InitialSensitivity& initial,const std::vector<TransientStep>& steps) {
    using namespace transient_detail;
    check(initial,steps);
    Vector g=initial.objective_parameter, next;
    for(std::size_t k=steps.size();k-->0;){
        const auto& s=steps[k];ensure(bool(s.solve_transpose),"missing transpose solver");
        Vector rhs=s.objective_state;
        if(k+1<steps.size())add_transpose_product(rhs,steps[k+1].previous_jacobian,next,-1.);
        auto lambda=s.solve_transpose(rhs);check_vector(lambda,rhs.size());
        for(std::size_t j=0;j<g.size();++j)g[j]+=s.objective_parameter[j];
        add_transpose_product(g,s.parameter_jacobian,lambda,-1.);
        next=std::move(lambda);
    }
    Vector initial_rhs=initial.objective_state;
    add_transpose_product(initial_rhs,steps.front().previous_jacobian,next,-1.);
    add_transpose_product(g,initial.state_parameter,initial_rhs,1.);
    return g;
}
inline Vector transient_tangent_gradient(const InitialSensitivity& initial,const std::vector<TransientStep>& steps) {
    using namespace transient_detail;
    check(initial,steps);
    Vector g=initial.objective_parameter;
    Matrix previous=initial.state_parameter;
    add_transpose_product(g,previous,initial.objective_state,1.);
    for(const auto& s:steps){
        ensure(bool(s.solve),"missing tangent solver");
        Matrix effective=s.parameter_jacobian;
        for(std::size_t i=0;i<effective.size();++i)for(std::size_t a=0;a<previous.size();++a)for(std::size_t j=0;j<g.size();++j)
            effective[i][j]+=s.previous_jacobian[i][a]*previous[a][j];
        previous=tangent_columns(effective,s.solve);
        for(std::size_t j=0;j<g.size();++j)g[j]+=s.objective_parameter[j];
        add_transpose_product(g,previous,s.objective_state,1.);
    }
    return g;
}
} // namespace eonopt
