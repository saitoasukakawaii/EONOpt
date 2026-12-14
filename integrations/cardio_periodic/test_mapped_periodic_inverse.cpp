#include "joint_periodic_inverse.hpp"
#include <iomanip>
#include <iostream>

namespace pc=eonopt::periodic_cardio;
namespace opt=eonopt;
namespace native=eon::cardio;
namespace be=eon::cardio::experimental;
using opt::Vector;
using opt::Matrix;

namespace {
void gate(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
const double resistance_unit=133.322/1e-6,pressure_unit=1000./133.322;
const Vector truth{1.9*resistance_unit,9.4/pressure_unit};
const Vector initial{1.3*resistance_unit,12.5/pressure_unit};
const std::vector<be::NativeRequest> grid{{.08,be::NativeRequestKind::smooth,"",""},
    {.22,be::NativeRequestKind::smooth,"",""},{.42,be::NativeRequestKind::smooth,"",""},
    {.7,be::NativeRequestKind::smooth,"",""},{1.,be::NativeRequestKind::smooth,"",""}};
struct Case {std::string name;double ea,rout;bool reverse;opt::ExperimentRole role;};
const std::vector<Case> cases{{"train_a",.35,2.4,false,opt::ExperimentRole::training},
    {"train_b",.65,4.6,true,opt::ExperimentRole::training},
    {"holdout",.45,3.1,true,opt::ExperimentRole::holdout}};

// Independent scalar BE recurrence, periodic fixed point from affine map.
Vector reference(const Vector& x,const Case& c){
    const double r=x[0]/resistance_unit,pa=x[1]*pressure_unit,pi=std::acos(-1.);
    const auto elastance=[&](double time){
        const double t=time==1.?0.:time;
        double activation=0.;
        if(t<.25)activation=.5*(1-std::cos(pi*t/.25));
        else if(t<.55)activation=.5*(1+std::cos(pi*(t-.25)/.3));
        return .6+c.ea*activation;
    };
    double a=1.,b=0.,last=0.;
    for(const auto& step:grid){
        const double h=step.end-last,den=1+h*elastance(step.end)*(1/r+1/c.rout);
        a/=den;b=(b+h*pa/r)/den;last=step.end;
    }
    const double v0=b/(1-a);
    double v=v0,pressure=0.,transport=0.;last=0.;
    for(std::size_t j=0;j<grid.size();++j){
        const auto t=grid[j].end,h=t-last;
        v=(v+h*pa/r)/(1+h*elastance(t)*(1/r+1/c.rout));
        if(j==2)pressure=elastance(t)*v;
        transport+=h*(pa-elastance(t)*v)/r;
        last=t;
    }
    return {v0,pressure,transport};
}
pc::PeriodicExperiment experiment(const Case& c){
    native::Config cfg;cfg.hr=60.;
    native::Node a;a.name="A";a.activation=native::Activation::pressure;a.pext=initial[1]*pressure_unit;
    native::Node h;h.name="H";h.activation=native::Activation::cosine;h.ep=.6;h.ea=c.ea;
    h.vinit=4.;h.rise=.25;h.fall=.3;
    native::Node b;b.name="B";b.activation=native::Activation::pressure;
    native::Branch in;in.name="inlet";in.from="A";in.to="H";in.r=initial[0]/resistance_unit;
    native::Branch out;out.name="outlet";out.from="H";out.to="B";out.r=c.rout;
    cfg.nodes={a,h,b};cfg.branches={in,out};
    be::HybridNetwork net(cfg);
    const auto n=net.names().size(),v=net.dof("V_H");
    Matrix basis(n,Vector(1)),left(1,Vector(n));basis[v][0]=1.;left[0][v]=1.;
    const auto y=reference(truth,c);using K=pc::ObservationKind;
    std::vector<pc::Observation> obs{{K::initial,0,"V_H","mL",y[0],.2},
        {K::endpoint,2,"P_H","mmHg",y[1],.1},{K::cycle_transport,0,"inlet","mL",y[2],.05}};
    std::vector<be::BEParameter> params{{be::BEParameterKind::resistance,"inlet"},
        {be::BEParameterKind::prescribed_pressure,"A"}};
    std::vector<pc::ParameterBinding> bindings{{"R:inlet",0,1./resistance_unit},
        {"P:A",1,pressure_unit}};
    if(c.reverse){std::reverse(params.begin(),params.end());std::reverse(bindings.begin(),bindings.end());}
    return {c.name,c.role,pc::Model(cfg,net.initial(),grid,basis,left,std::move(params),std::move(obs)),
            std::move(bindings),1.};
}
std::vector<pc::PeriodicExperiment> experiments(){
    std::vector<pc::PeriodicExperiment> result;
    for(const auto& c:cases)result.push_back(experiment(c));
    return result;
}
}
int main()try{
    const opt::ParameterSpace space({{"R_si",1.*resistance_unit,4.*resistance_unit,opt::Scale::logarithmic},
                                    {"P_kPa",6./pressure_unit,16./pressure_unit}});
    opt::TrustOptions options;options.gradient_tolerance=1e-8;options.max_evaluations=80;
    options.max_iterations=80;options.cg_relative_tolerance=1e-3;
    bool rejected=false;
    try{(void)pc::fit_periodic_models(space,experiments(),initial,160,0,options);}
    catch(const std::invalid_argument&){rejected=true;}
    gate(rejected,"missing holdout budget accepted");
    const auto result=pc::fit_periodic_models(space,experiments(),initial,160,1,options);
    const auto& fit=result.training;
    gate(fit.fit.optimizer.stop==opt::TrustStop::stationary&&fit.fit.optimizer.projected_gradient<=1e-8,
         "mapped periodic stationarity");
    gate(fit.fit.model_evaluations<=160&&result.holdout_model_evaluations==1,"mapped periodic budget");
    gate(std::abs(fit.physical[0]/resistance_unit-1.9)<2e-6&&
         std::abs(fit.physical[1]*pressure_unit-9.4)<2e-6,"mapped periodic recovery");
    gate(result.holdout.value()<1e-10&&result.holdout.rows()==3,"mapped periodic holdout");
    const auto z=space.normalize(fit.physical);
    for(std::size_t j=0;j<z.size();++j){
        auto lo=z,hi=z;lo[j]-=1e-5;hi[j]+=1e-5;
        const auto a=reference(space.denormalize(lo),cases.back()),b=reference(space.denormalize(hi),cases.back());
        Vector direction(z.size());direction[j]=1.;
        const auto actual=result.holdout.apply(direction);
        const Vector sigma{.2,.1,.05};
        for(std::size_t i=0;i<actual.size();++i){
            const double fd=(b[i]-a[i])/(2e-5*sigma[i]);
            gate(std::abs(fd-actual[i])/(1+std::abs(fd))<2e-7,"mapped periodic independent FD");
        }
    }
    std::cout<<std::setprecision(17)<<"MAPPED_PERIODIC R "<<fit.physical[0]/resistance_unit
             <<" P "<<fit.physical[1]*pressure_unit<<" training "<<fit.fit.model_evaluations
             <<" holdout "<<result.holdout_model_evaluations<<" held_objective "<<result.holdout.value()<<'\n';
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
