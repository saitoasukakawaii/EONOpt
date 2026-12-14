#pragma once
#include <eonopt/trust_newton.hpp>
#include <eoncardio0d/experimental/native_shooting.hpp>
#include <map>
#include <utility>

namespace eonopt::periodic_cardio {
namespace native=eon::cardio;
namespace be=eon::cardio::experimental;

// Fixed absolute phase; endpoint and interval indices are zero based.
// The cycle transport and initial coordinate have no step index (use zero).
enum class ObservationKind { initial, endpoint, interval_transport, cycle_transport };
struct Observation {
    ObservationKind kind;
    std::size_t step;
    std::string name,unit;
    double target,sigma;
};
struct Evaluation {
    Vector predicted,residual,gradient,adjoint_gradient;
    Matrix jacobian; // weighted residual derivative in physical coordinates
    double objective=0.,closure_error=0.,adjoint_error=0.;
    unsigned shooting_iterations=0,shooting_evaluations=0;
};

inline void require(bool ok,const char* what){if(!ok)throw std::invalid_argument(what);}
inline std::string coordinate_unit(const std::string& name){
    if(name.rfind("P_",0)==0)return "mmHg";
    if(name.rfind("V_",0)==0)return "mL";
    if(name.rfind("Q_",0)==0)return "mL/s";
    throw std::invalid_argument("Unsupported periodic observation coordinate");
}
inline std::string parameter_label(const be::BEParameter& p){
    if(p.kind==be::BEParameterKind::resistance)return "R:"+p.name;
    if(p.kind==be::BEParameterKind::prescribed_pressure)return "P:"+p.name;
    throw std::invalid_argument("Unsupported periodic inverse parameter kind");
}

// Additive bridge to the pinned upstream experimental solver. The supplied
// phase chart and immutable initial differential history define the problem.
// No finite differences, interpolation, event handling or optimizer-side
// perturbation of the accepted native orbit are used by this class.
class Model {
    struct Slot {Observation observation;std::size_t index;};
    native::Config cfg_;
    be::HybridNetwork::State seed_;
    std::vector<be::NativeRequest> grid_;
    Matrix basis_,left_;
    std::vector<be::BEParameter> parameters_;
    std::vector<std::string> labels_,coordinates_;
    std::vector<Slot> slots_;

    native::Config configuration(const Vector& physical)const{
        require(physical.size()==parameters_.size()&&be::implicit_detail::finite(physical),
                "Invalid periodic inverse parameter vector");
        auto c=cfg_;
        for(std::size_t j=0;j<parameters_.size();++j){
            const auto& p=parameters_[j];
            std::size_t matches=0;
            if(p.kind==be::BEParameterKind::resistance){
                require(physical[j]>0.,"Resistance must be positive");
                for(auto& b:c.branches)if(b.name==p.name&&b.cq==0.&&b.r>0.){
                    b.r=physical[j];++matches;
                }
            }else if(p.kind==be::BEParameterKind::prescribed_pressure){
                for(auto& node:c.nodes)if(node.name==p.name&&node.activation==native::Activation::pressure){
                    node.pext=physical[j];++matches;
                }
            }
            require(matches==1,"Periodic inverse parameter must name one supported component");
        }
        return c;
    }
public:
    Model(native::Config cfg,be::HybridNetwork::State seed,
            std::vector<be::NativeRequest> grid,Matrix basis,Matrix left,
            std::vector<be::BEParameter> parameters,std::vector<Observation> observations)
        :cfg_(std::move(cfg)),seed_(std::move(seed)),grid_(std::move(grid)),
         basis_(std::move(basis)),left_(std::move(left)),parameters_(std::move(parameters)){
        require(!cfg_.rk4&&parameters_.size()>0&&parameters_.size()<=32&&
                !grid_.empty()&&grid_.size()<=1000&&
                !observations.empty()&&observations.size()<=512,
                "Invalid periodic inverse dimensions");
        require(cfg_.hearts.empty()&&cfg_.diaphragms.empty()&&cfg_.coronary.empty(),
                "Unsupported coupled mechanics in periodic inverse");
        for(const auto& b:cfg_.branches)
            require(!b.valve&&!b.dynamic_valve&&!b.bed&&b.cq==0.&&b.k==0.&&b.r>0.,
                    "Periodic inverse currently requires smooth linear R/RL branches");
        for(const auto& r:grid_)
            require(r.kind==be::NativeRequestKind::smooth&&r.branch.empty()&&r.event.empty(),
                    "Periodic inverse does not support hybrid event requests");
        be::HybridNetwork net(cfg_);
        coordinates_=net.names();
        require(seed_.value.x.size()==coordinates_.size()&&seed_.value.xdot.size()==coordinates_.size(),
                "Periodic inverse seed dimension");
        for(const auto& p:parameters_){
            const auto label=parameter_label(p);
            require(std::find(labels_.begin(),labels_.end(),label)==labels_.end(),
                    "Duplicate periodic inverse parameter");
            labels_.push_back(label);
        }
        // Resolve observations and units against the exact expanded layout.
        for(const auto& o:observations){
            require(std::isfinite(o.target)&&std::isfinite(o.sigma)&&o.sigma>0.,
                    "Invalid periodic observation target or sigma");
            std::size_t index=0;
            if(o.kind==ObservationKind::initial||o.kind==ObservationKind::endpoint){
                require(o.unit==coordinate_unit(o.name),"Periodic coordinate unit mismatch");
                index=net.dof(o.name);
            }else if(o.kind==ObservationKind::interval_transport||o.kind==ObservationKind::cycle_transport){
                require(o.unit=="mL","Periodic transport unit must be mL");
                auto it=std::find_if(cfg_.branches.begin(),cfg_.branches.end(),
                                     [&](const native::Branch& b){return b.name==o.name;});
                require(it!=cfg_.branches.end(),"Unknown periodic transport branch");
                index=static_cast<std::size_t>(it-cfg_.branches.begin());
            }else throw std::invalid_argument("Unknown periodic observation kind");
            if(o.kind==ObservationKind::initial||o.kind==ObservationKind::cycle_transport)
                require(o.step==0,"Initial/cycle observation has no step index");
            else require(o.step<grid_.size(),"Periodic observation outside grid");
            slots_.push_back({o,index});
        }
    }
    const std::vector<std::string>& parameter_labels()const noexcept{return labels_;}
    std::size_t observation_count()const noexcept{return slots_.size();}

    Evaluation evaluate(const Vector& physical)const{
        using namespace be::trajectory_detail;
        const auto c=configuration(physical);
        const auto orbit=be::native_periodic_shooting(c,seed_,grid_,basis_,left_,parameters_);
        const auto& t=orbit.trajectory;
        const auto n=coordinates_.size(),m=parameters_.size(),k=c.branches.size();
        require(t.coordinates==coordinates_&&t.steps.size()==grid_.size()&&
                t.net_ml.size()==k&&t.events.empty(),"Periodic inverse native layout changed");
        shape(orbit.initial_parameter,n,m);
        Matrix sensitivity=orbit.initial_parameter,total(k,Vector(m));
        std::vector<Matrix> state,transport;
        for(const auto& step:t.steps){
            auto integral=multiply(step.net_state,sensitivity,m);
            add(integral,step.net_parameter,m);add(total,integral,m);
            auto next=multiply(step.state,sensitivity,m);
            add(next,step.parameter,m);
            transport.push_back(std::move(integral));
            state.push_back(next);
            sensitivity=std::move(next);
        }
        // The implicit periodic initial-state derivative must be included
        // in the endpoint and total transport derivatives.
        auto terminal=multiply(t.state,orbit.initial_parameter,m);add(terminal,t.parameter,m);
        auto cycle=multiply(t.net_state,orbit.initial_parameter,m);add(cycle,t.net_parameter,m);
        for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<m;++j)
            if(!close(terminal[i][j],sensitivity[i][j],1e-9))
                throw std::runtime_error("Periodic endpoint chain mismatch");
        for(std::size_t i=0;i<k;++i)for(std::size_t j=0;j<m;++j)
            if(!close(cycle[i][j],total[i][j],1e-9))
                throw std::runtime_error("Periodic transport chain mismatch");

        Evaluation out;out.gradient=Vector(m);out.adjoint_gradient=Vector(m);
        out.closure_error=orbit.period_map.closure_error;
        out.shooting_iterations=orbit.iterations;out.shooting_evaluations=orbit.evaluations;
        Vector initial_cotangent(n);
        std::vector<be::NativeStepObjective> objective(t.steps.size(),{Vector(n),Vector(k),0.});
        for(const auto& slot:slots_){
            const auto& o=slot.observation;const auto i=slot.index,j=o.step;
            double value=0.;Vector derivative;
            if(o.kind==ObservationKind::initial){
                value=t.initial.value.x[i];derivative=orbit.initial_parameter[i];
            }else if(o.kind==ObservationKind::endpoint){
                value=t.steps[j].accepted.state.value.x[i];derivative=state[j][i];
            }else if(o.kind==ObservationKind::interval_transport){
                value=t.steps[j].accepted.net_ml[i];derivative=transport[j][i];
            }else{
                value=t.net_ml[i];derivative=total[i];
            }
            const double residual=(value-o.target)/o.sigma,weight=residual/o.sigma;
            require(std::isfinite(value)&&std::isfinite(residual)&&std::isfinite(weight),
                    "Nonfinite periodic residual");
            for(double& v:derivative)v/=o.sigma;
            require(be::implicit_detail::finite(derivative),"Nonfinite periodic Jacobian row");
            out.predicted.push_back(value);out.residual.push_back(residual);
            out.jacobian.push_back(std::move(derivative));
            out.objective+=.5*residual*residual;
            if(o.kind==ObservationKind::initial)initial_cotangent[i]+=weight;
            else if(o.kind==ObservationKind::endpoint)objective[j].endpoint[i]+=weight;
            else if(o.kind==ObservationKind::interval_transport)objective[j].transport[i]+=weight;
            else for(auto& step:objective)step.transport[i]+=weight;
        }
        require(std::isfinite(out.objective),"Nonfinite periodic objective");
        transpose_add(out.gradient,out.jacobian,out.residual);
        // Native reverse sweep is for fixed previous differential history.
        // Pull back the initial cotangent through the periodic fixed point,
        // including direct initial algebraic observations, exactly once.
        auto adj=be::native_adjoint(t,Vector(n),objective);
        for(std::size_t i=0;i<n;++i)adj.initial[i]+=initial_cotangent[i];
        out.adjoint_gradient=std::move(adj.parameter);
        transpose_add(out.adjoint_gradient,orbit.initial_parameter,adj.initial);
        for(std::size_t j=0;j<m;++j){
            const double a=out.gradient[j],b=out.adjoint_gradient[j];
            const double error=std::abs(a-b)/(1+std::max(std::abs(a),std::abs(b)));
            out.adjoint_error=std::max(out.adjoint_error,error);
            if(error>1e-9)throw std::runtime_error("Periodic tangent/adjoint gradient mismatch");
        }
        return out;
    }
};

struct FitResult {TrustResult optimizer;Vector physical;std::size_t orbit_evaluations=0;};

// Cache only small weighted residual/Jacobian snapshots. All trial solves
// start from the immutable phase seed. A failed native solve propagates as
// a failure; it cannot be converted to an accepted fake objective.
inline FitResult fit(const Model& model,const ParameterSpace& space,
        const Vector& initial,const TrustOptions& options={}){
    const auto m=space.size();
    require(m==model.parameter_labels().size()&&options.max_evaluations>0&&
            options.max_evaluations<=256,"Invalid periodic fit parameter or evaluation budget");
    for(std::size_t j=0;j<m;++j)
        require(space.parameters()[j].name==model.parameter_labels()[j],
                "Periodic fit parameter order mismatch");
    struct Snapshot {double value;Vector gradient;Matrix jacobian;};
    std::map<Vector,Snapshot> cache;
    std::size_t solves=0;
    const auto fg=[&](const Vector& u,Vector& gradient){
        auto it=cache.find(u);
        if(it==cache.end()){
            if(solves>=options.max_evaluations)throw BudgetExhausted();
            ++solves;
            auto z=model.evaluate(space.denormalize(u));
            const auto scale=space.physical_per_unit(u);
            for(std::size_t j=0;j<m;++j){
                z.adjoint_gradient[j]*=scale[j];
                for(auto& row:z.jacobian)row[j]*=scale[j];
            }
            it=cache.emplace(u,Snapshot{z.objective,std::move(z.adjoint_gradient),
                                      std::move(z.jacobian)}).first;
        }
        gradient=it->second.gradient;return it->second.value;
    };
    const auto hv=[&](const Vector& u,const Vector& v){
        const auto it=cache.find(u);
        require(it!=cache.end()&&v.size()==m,"Missing periodic linearization");
        Vector out(m);
        // PSD Gauss-Newton action from the accepted exact weighted Jacobian.
        // No new shooting, FD or explicit normal matrix during the action.
        for(const auto& row:it->second.jacobian){
            const double z=trust_detail::dot(row,v);
            for(std::size_t j=0;j<m;++j)out[j]+=row[j]*z;
        }
        return out;
    };
    auto result=trust_newton(fg,hv,space.normalize(initial),Vector(m),Vector(m,1.),options);
    auto physical=space.denormalize(result.x);
    return {std::move(result),std::move(physical),solves};
}

} // namespace eonopt::periodic_cardio
