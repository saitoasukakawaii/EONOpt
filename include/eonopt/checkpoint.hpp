#pragma once
#include "eonopt/transient.hpp"

namespace eonopt {
// In-memory segment checkpoint/recompute reference implementation. advance
// must be deterministic, side-effect free, and use fixed accepted time steps.
// For adaptive integrators the accepted step schedule is part of caller state.
using AdvanceStep=std::function<Vector(std::size_t,const Vector&)>;
using LinearizeStep=std::function<TransientStep(std::size_t,const Vector&,const Vector&)>;
struct StateCheckpoint { std::size_t step; Vector state; };
inline std::vector<StateCheckpoint> record_checkpoints(const Vector& initial,std::size_t steps,
                                                        std::size_t stride,const AdvanceStep& advance) {
    ensure(!initial.empty()&&steps>0&&stride>0&&bool(advance)&&steps<std::numeric_limits<std::size_t>::max(),"invalid checkpoint setup");
    require_finite(initial);std::vector<StateCheckpoint> out{{0,initial}};Vector u=initial;
    for(std::size_t k=1;k<=steps;++k){u=advance(k,u);ensure(!u.empty(),"empty replay state");require_finite(u);if(k%stride==0||k==steps)out.push_back({k,u});}
    return out;
}
struct ReplayResult { Vector gradient; std::size_t recomputed_steps, peak_segment_states; };
inline ReplayResult replay_adjoint(const InitialSensitivity& initial,const std::vector<StateCheckpoint>& checkpoints,
                                  const AdvanceStep& advance,const LinearizeStep& linearize,double replay_tolerance=1e-12) {
    using namespace transient_detail;
    ensure(checkpoints.size()>=2&&checkpoints.front().step==0&&bool(advance)&&bool(linearize)&&std::isfinite(replay_tolerance)&&replay_tolerance>=0,"invalid replay checkpoints");
    const auto d=initial.objective_parameter.size();
    ensure(d>0&&!initial.objective_state.empty()&&checkpoints.front().state.size()==initial.objective_state.size(),"initial replay dimension");
    check_matrix(initial.state_parameter,initial.objective_state.size(),d);require_finite(initial.objective_parameter);require_finite(initial.objective_state);
    for(std::size_t i=0;i<checkpoints.size();++i){ensure(!checkpoints[i].state.empty(),"empty checkpoint");require_finite(checkpoints[i].state);if(i)ensure(checkpoints[i].step>checkpoints[i-1].step,"unordered checkpoints");}
    ReplayResult out{initial.objective_parameter,0,0};Vector carry;
    for(std::size_t segment=checkpoints.size()-1;segment>0;--segment){
        const auto& start=checkpoints[segment-1];const auto& end=checkpoints[segment];
        Matrix states{start.state};
        for(std::size_t k=start.step;k<end.step;++k){auto v=advance(k+1,states.back());ensure(!v.empty(),"empty replay state");require_finite(v);states.push_back(std::move(v));++out.recomputed_steps;}
        out.peak_segment_states=std::max(out.peak_segment_states,states.size());
        ensure(states.back().size()==end.state.size(),"replay checkpoint dimension");
        for(std::size_t i=0;i<end.state.size();++i)ensure(std::abs(states.back()[i]-end.state[i])<=replay_tolerance*std::max(1.,std::abs(end.state[i])),"checkpoint replay diverged");
        for(std::size_t j=states.size()-1;j>0;--j){
            auto s=linearize(start.step+j,states[j-1],states[j]);
            const auto n=states[j].size();check_vector(s.objective_state,n);check_vector(s.objective_parameter,d);
            check_matrix(s.previous_jacobian,n,states[j-1].size());check_matrix(s.parameter_jacobian,n,d);
            ensure(bool(s.solve_transpose),"missing replay transpose solve");
            auto rhs=s.objective_state;if(!carry.empty()){check_vector(carry,n);for(std::size_t i=0;i<n;++i)rhs[i]+=carry[i];}
            auto lambda=s.solve_transpose(rhs);check_vector(lambda,n);
            for(std::size_t i=0;i<d;++i)out.gradient[i]+=s.objective_parameter[i];
            add_transpose_product(out.gradient,s.parameter_jacobian,lambda,-1.);
            carry=Vector(states[j-1].size());add_transpose_product(carry,s.previous_jacobian,lambda,-1.);
        }
    }
    auto rhs=initial.objective_state;check_vector(carry,rhs.size());for(std::size_t i=0;i<rhs.size();++i)rhs[i]+=carry[i];
    add_transpose_product(out.gradient,initial.state_parameter,rhs,1.);return out;
}
} // namespace eonopt
