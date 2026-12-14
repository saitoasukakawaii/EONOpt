#include <eonopt/cardio_discrepancy.hpp>
#include <eonopt/design_uq.hpp>
#include <eoncardiocoupling/cardio0d_adapter.hpp>
#include <eoncardiocoupling/cardio1d_adapter.hpp>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
using namespace eon::cardio::coupling;
namespace native=eon::cardio;
namespace opt=eonopt;

namespace {
constexpr double base=10000.,dt=1./2048.,reference_E=700000.;
constexpr int steps=32;
void gate(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
native::Node pressure(std::string name,double pa){
    native::Node n;n.name=std::move(name);n.activation=native::Activation::pressure;n.pext=pa/pa_per_mmhg;return n;
}
native::Node storage(double pa,double C){
    native::Node n;n.name="S";n.ep=1./C;n.v0=20.;n.vinit=n.v0+C*pa/pa_per_mmhg;return n;
}
native::Branch edge(std::string name,std::string from,std::string to,double r){
    native::Branch b;b.name=std::move(name);b.from=std::move(from);b.to=std::move(to);b.r=r;return b;
}
native::Config circuit(double r,double C){
    native::Config c;c.nodes={pressure("left",base),storage(base,C),pressure("right",base)};
    c.branches={edge("proximal","left","S",r),edge("distal","S","right",.85)};
    return c;
}
native::Config terminal(double r,double reservoir_pa){
    auto c=circuit(r,.08);c.nodes[1]=storage(reservoir_pa,.08);
    c.nodes[2]=pressure("right",reservoir_pa);return c;
}
std::unique_ptr<Cardio1DAdapter> tube(double stiffness){
    auto yaml=YAML::Load(R"(
blood: {rho: 1060, mu: 0.004, sigma: 0.5}
solver: {Period: 0.8, Ccfl: 0.5}
network:
  - {label: tube, sn: 1, tn: 2, L: 0.1, M: 20, R0: 0.003, E: 700000, h0: 0.0003, Pd: 10000, inlet: external, outletType: external}
)");
    yaml["network"][0]["E"]=reference_E*stiffness;
    auto net=std::make_unique<eon::cardio1d::CoupledNetwork>(yaml);
    gate(net->ports().size()==2&&net->ports()[0].node==1&&net->ports()[1].node==2,"native 1D port order");
    return std::make_unique<Cardio1DAdapter>(std::move(net));
}
double pulse(int k,double amplitude){
    return base+amplitude*(.8+.2*std::sin(2*std::acos(-1.)*(k+1)/steps));
}
void put(opt::CardioResponse& out,const char* channel,const char* unit,double t0,double t1,double v){
    out.layout.push_back({channel,unit,t0,t1});out.values.push_back(v);
}
void ports(opt::CardioResponse& out,int k,const Vector& v){
    gate(v.size()==2,"port response dimension");
    put(out,"left_inward_volume","m3",k*dt,(k+1)*dt,v[0]);
    put(out,"right_inward_volume","m3",k*dt,(k+1)*dt,v[1]);
}
Vector scales(const opt::CardioResponse& x){
    Vector out;for(const auto& slot:x.layout){
        if(slot.unit=="m3")out.push_back(1e-9);
        else if(slot.unit=="Pa")out.push_back(100.);
        else throw std::logic_error("unknown observation unit");
    }return out;
}
double error(const opt::CardioResponse& a,const opt::CardioResponse& b){
    return opt::cardio_squared_error(a,b,scales(b))/static_cast<double>(b.values.size());
}
struct Response {opt::CardioResponse data;double mass=0.,junction=0.;std::size_t trials=0;};
Response zero_d(double r,double C,double amplitude,bool sample_pressure=true){
    Cardio0DAdapter model(circuit(r,C),{"left","right"},dt);
    Response out;double ledger=0.;
    for(int k=0;k<steps;++k){
        const auto v=model.advance(k*dt,dt,{pulse(k,amplitude),base});
        ports(out.data,k,v);ledger+=v[0]+v[1];
        if(sample_pressure)put(out.data,"storage_pressure","Pa",(k+1)*dt,(k+1)*dt,model.state().p[1]*pa_per_mmhg);
        out.mass=std::max(out.mass,std::abs(model.storage_change_m3()-ledger));
    }
    gate(out.mass<1e-13,"native 0D inventory");return out;
}
// Independent discrete backward Euler RC oracle; does not call upstream
// solver, adapter, or optimizer. Resistances in mmHg*s/mL.
opt::CardioResponse rc_oracle(double r,double C,double amplitude){
    opt::CardioResponse out;double p=base/pa_per_mmhg;
    for(int k=0;k<steps;++k){
        const double pin=pulse(k,amplitude)/pa_per_mmhg,pout=base/pa_per_mmhg;
        p=(p+dt/C*(pin/r+pout/.85))/(1.+dt/C*(1./r+1./.85));
        ports(out,k,{dt*m3_per_ml*(pin-p)/r,dt*m3_per_ml*(pout-p)/.85});
        put(out,"storage_pressure","Pa",(k+1)*dt,(k+1)*dt,p*pa_per_mmhg);
    }
    return out;
}
Response one_d(double stiffness,double amplitude){
    auto model=tube(stiffness);const double initial=model->network().volume();
    Response out;double ledger=0.;
    for(int k=0;k<steps;++k){
        const auto v=model->advance(k*dt,dt,{pulse(k,amplitude),base});
        ports(out.data,k,v);ledger+=v[0]+v[1];
        out.mass=std::max(out.mass,std::abs(model->network().volume()-initial-ledger));
        gate(model->network().time()==(k+1)*dt,"native 1D fixed clock");
    }
    gate(out.mass<1e-13,"native 1D inventory");return out;
}
Response coupled(double r,double stiffness,double amplitude,bool replay=false){
    std::vector<std::unique_ptr<Model>> models;
    models.push_back(std::make_unique<Cardio0DAdapter>(terminal(r,base+amplitude),std::vector<std::string>{"left"},dt));
    models.push_back(tube(stiffness));
    models.push_back(std::make_unique<Cardio0DAdapter>(terminal(.85,base),std::vector<std::string>{"left"},dt));
    Coupler c(std::move(models),{{"proximal",{{0,0},{1,0}},base},{"distal",{{1,1},{2,0}},base}});
    auto get0=[&](std::size_t i)->const Cardio0DAdapter&{return dynamic_cast<const Cardio0DAdapter&>(c.model(i));};
    auto get1=[&]()->const Cardio1DAdapter&{return dynamic_cast<const Cardio1DAdapter&>(c.model(1));};
    const double initial=get1().network().volume();Vector ledger(3);
    Options options;options.abs_flow_tol=1e-13;options.rel_flow_tol=1e-9;options.flow_scale_m3_s=1e-7;
    Response out;
    for(int k=0;k<steps;++k){
        const auto s=c.step(dt,options);
        gate(s.start_s==k*dt&&s.end_s==(k+1)*dt&&get1().network().time()==s.end_s,"native coupled clock");
        gate(s.pressure_pa.size()==2&&s.inward_volume_m3.size()==3,"native coupled output");
        ports(out.data,k,s.inward_volume_m3[1]);
        put(out.data,"proximal_pressure","Pa",s.end_s,s.end_s,s.pressure_pa[0]);
        put(out.data,"distal_pressure","Pa",s.end_s,s.end_s,s.pressure_pa[1]);
        for(std::size_t i=0;i<3;++i)ledger[i]+=std::accumulate(s.inward_volume_m3[i].begin(),s.inward_volume_m3[i].end(),0.);
        out.mass=std::max({out.mass,std::abs(get0(0).storage_change_m3()-get0(0).other_external_inward_m3()-ledger[0]),
            std::abs(get1().network().volume()-initial-ledger[1]),
            std::abs(get0(2).storage_change_m3()-get0(2).other_external_inward_m3()-ledger[2])});
        for(double j:s.junction_volume_residual_m3)out.junction=std::max(out.junction,std::abs(j));
        out.trials+=s.model_trials;
    }
    gate(out.mass<1e-12&&out.junction<1e-12,"native coupled conservation");
    if(replay){
        auto restored=c.clone();std::stringstream checkpoint;c.save_checkpoint(checkpoint);
        restored.load_checkpoint(checkpoint);const auto a=c.step(dt,options),b=restored.step(dt,options);
        gate(a.pressure_pa==b.pressure_pa&&a.inward_volume_m3==b.inward_volume_m3,"native coupled restart replay");
    }
    return out;
}
void report(std::ostream& raw,const std::string& name,const opt::CardioResponse& predicted,const opt::CardioResponse& target){
    opt::require_cardio_layout(predicted,target);
    for(std::size_t i=0;i<predicted.values.size();++i){
        const auto& s=predicted.layout[i];
        raw<<name<<','<<s.channel<<','<<s.unit<<','<<s.start_s<<','<<s.end_s<<','<<predicted.values[i]<<','<<target.values[i]<<'\n';
    }
}
void inverse0(std::ostream& raw){
    constexpr double r=1.37,C=.08;
    const auto observed=rc_oracle(r,C,180.),hold=rc_oracle(r,C,260.);
    const auto exact=zero_d(r,C,180.);
    gate(error(exact.data,observed)<1e-14,"native 0D independent discrete RC oracle");
    opt::ParameterSpace space({{"R_mmhg_s_per_ml",.65,2.1}});
    opt::OptimizeOptions o;o.max_evaluations=100;o.step_tolerance=1e-7;
    auto objective=[&](const opt::Vector& p){return error(zero_d(p[0],C,180.).data,observed);};
    const double initial=objective({.8});const auto result=opt::pattern_search(space,objective,{.8},o);
    const auto final=zero_d(result.parameters[0],C,260.);
    const double held=error(final.data,hold),relative=std::abs(result.parameters[0]/r-1.);
    gate(result.stop==opt::StopReason::converged&&relative<1e-5&&result.objective<1e-8*initial&&held<1e-9,"0D inverse");
    report(raw,"0d_holdout",final.data,hold);
    std::cout<<"CARDIO_INVERSE kind=0d R="<<result.parameters[0]<<" truth_R="<<r<<" parameter_error="<<relative<<" initial="<<initial<<" final="<<result.objective
        <<" heldout="<<held<<" mass="<<final.mass<<" evaluations="<<result.evaluations<<" PASS\n";
}
void inverse1(std::ostream& raw){
    constexpr double truth=1.18;
    const auto observed=one_d(truth,180.).data,hold=one_d(truth,260.).data;
    opt::ParameterSpace space({{"E_over_700000Pa",.7,1.5}});
    opt::OptimizeOptions o;o.max_evaluations=100;o.step_tolerance=1e-6;
    auto objective=[&](const opt::Vector& p){return error(one_d(p[0],180.).data,observed);};
    const double initial=objective({.85});const auto result=opt::pattern_search(space,objective,{.85},o);
    const auto final=one_d(result.parameters[0],260.);
    const double held=error(final.data,hold),relative=std::abs(result.parameters[0]/truth-1.);
    gate(initial>0.&&result.stop==opt::StopReason::converged&&relative<1e-4&&result.objective<1e-6*initial&&held<1e-6,"native 1D stiffness inverse");
    report(raw,"1d_holdout",final.data,hold);
    std::cout<<"CARDIO_INVERSE kind=1d E_pa="<<reference_E*result.parameters[0]<<" truth_E_pa="<<reference_E*truth<<" parameter_error="<<relative<<" initial="<<initial<<" final="<<result.objective
        <<" heldout="<<held<<" mass="<<final.mass<<" evaluations="<<result.evaluations<<" PASS\n";
}
void inverse_joint(std::ostream& raw){
    constexpr double R=1.37,E=1.18,C=.08;
    const auto a=rc_oracle(R,C,180.),b=one_d(E,180.).data,j=coupled(R,E,220.).data;
    const auto held=coupled(R,E,310.).data;
    opt::ParameterSpace space({{"R_mmhg_s_per_ml",.65,2.1},{"E_over_700000Pa",.7,1.5}});
    opt::OptimizeOptions o;o.max_evaluations=400;o.step_tolerance=1e-5;
    // Joint data include native coupled junction signals AND two independent
    // stand-alone excitation experiments to remove an artificial R/E valley.
    const double sa=error(zero_d(.8,C,180.).data,a),sb=error(one_d(.85,180.).data,b),sj=error(coupled(.8,.85,220.).data,j);
    gate(std::min({sa,sb,sj})>0.,"joint calibration sensitivity");
    auto objective=[&](const opt::Vector& p){
        return error(zero_d(p[0],C,180.).data,a)/sa+error(one_d(p[1],180.).data,b)/sb+error(coupled(p[0],p[1],220.).data,j)/sj;
    };
    const double initial=objective({.8,.85});const double initial_held=error(coupled(.8,.85,310.).data,held);
    const auto result=opt::pattern_search(space,objective,{.8,.85},o);
    const auto final=coupled(result.parameters[0],result.parameters[1],310.,true);
    const double e=std::max(std::abs(result.parameters[0]/R-1.),std::abs(result.parameters[1]/E-1.)),he=error(final.data,held);
    gate(result.stop==opt::StopReason::converged&&e<.003&&result.objective<1e-4*initial&&he<1e-3*initial_held,"native joint inverse");
    report(raw,"joint_holdout",final.data,held);
    std::cout<<"CARDIO_INVERSE kind=joint R="<<result.parameters[0]<<" truth_R="<<R<<" E_pa="<<reference_E*result.parameters[1]<<" truth_E_pa="<<reference_E*E<<" parameter_error="<<e<<" initial="<<initial<<" final="<<result.objective
        <<" heldout="<<he<<" heldout_initial="<<initial_held<<" mass="<<final.mass<<" junction="<<final.junction
        <<" evaluations="<<result.evaluations<<" model_trials_last="<<final.trials<<" PASS\n";
}
void discrepancy(std::ostream& raw){
    // Fixed geometry and excitation protocol. This two-port lumped RC
    // is a deliberately coarse surrogate of the native elastic tube;
    // fit only paired model differences, not patient measurement noise.
    std::vector<opt::CardioFidelityPair> pairs;
    for(double a:{80.,90.,110.,120.}){
        auto low=zero_d(1.37,.08,a,false).data,high=one_d(1.18,a).data;
        report(raw,"discrepancy_train_"+std::to_string(int(a)),low,high);
        pairs.push_back({std::to_string(int(a)),{std::move(low),std::move(high)}});
    }
    const auto fit=opt::fit_paired_cardio_discrepancy(pairs);
    const auto m=fit.bias.size();opt::Matrix measurement(m,opt::Vector(m));
    constexpr double measurement_variance=4e-20; // supplied synthetic noise (m3)^2
    double discrepancy_trace=0.;
    for(std::size_t i=0;i<m;++i){
        measurement[i][i]=measurement_variance;
        for(double x:fit.factor[i])discrepancy_trace+=x*x;
    }
    opt::CorrelatedGaussian likelihood(measurement,fit.factor,fit.bias);
    double uncorrected=0.,corrected=0.,nll=0.;
    for(double a:{95.,105.}){
        auto low=zero_d(1.37,.08,a,false).data,high=one_d(1.18,a).data;
        auto pred=fit.corrected(std::to_string(int(a)),low);
        uncorrected+=error(low,high);corrected+=error(pred,high);
        nll+=likelihood.negative_log_likelihood(low.values,high.values);
        report(raw,"discrepancy_raw_"+std::to_string(int(a)),low,high);
        report(raw,"discrepancy_corrected_"+std::to_string(int(a)),pred,high);
    }
    gate(uncorrected>0.&&corrected<uncorrected&&std::isfinite(nll)&&std::isfinite(discrepancy_trace)&&discrepancy_trace>0.,"held-out paired model discrepancy improvement");
    std::cout<<"CARDIO_DISCREPANCY levels=2 training=4 heldout=2 raw="<<uncorrected<<" corrected="<<corrected<<" discrepancy_trace_m6="<<discrepancy_trace<<" measurement_variance_m6="<<measurement_variance<<" nll="<<nll<<" PASS\n";
}
}
int main(int argc,char** argv)try{
    if(argc!=3)throw std::invalid_argument("usage: eonopt_native_cardio MODE raw.csv");
    std::ofstream raw(argv[2]);if(!raw)throw std::runtime_error("cannot open evidence CSV");
    raw<<std::setprecision(17)<<"case,channel,unit,start_s,end_s,predicted,observed\n";std::cout<<std::setprecision(17);
    const std::string mode=argv[1];
    if(mode=="0d")inverse0(raw);
    else if(mode=="1d")inverse1(raw);
    else if(mode=="joint")inverse_joint(raw);
    else if(mode=="discrepancy")discrepancy(raw);
    else throw std::invalid_argument("unknown native inverse mode");
    raw.close();gate(bool(raw),"evidence CSV write failed");return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
