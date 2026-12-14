#include "periodic_inverse.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace pc=eonopt::periodic_cardio;
namespace opt=eonopt;
namespace native=eon::cardio;
namespace be=eon::cardio::experimental;
using opt::Vector;
using opt::Matrix;

namespace {
void gate(bool b,const char* message){if(!b)throw std::runtime_error(message);}
void near(double a,double b,double tolerance,const char* message){
    if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>tolerance){
        std::cerr<<std::setprecision(17)<<message<<": "<<a<<" vs "<<b<<'\n';
        throw std::runtime_error(message);
    }
}
const std::vector<be::NativeRequest> grid{{.1,be::NativeRequestKind::smooth,"",""},
    {.2,be::NativeRequestKind::smooth,"",""},{.35,be::NativeRequestKind::smooth,"",""},
    {.5,be::NativeRequestKind::smooth,"",""},{.7,be::NativeRequestKind::smooth,"",""},
    {1.,be::NativeRequestKind::smooth,"",""}};
const Vector sigma{.2,.1,.2,.03,.1,.2},truth{2.3,11.4},start{1.3,7.5};

// Independent affine scalar discrete recurrence, not a native solver or
// optimizer call. Solve the periodic initial volume analytically.
Vector oracle(const Vector& p,double ea,double rout){
    const double r=p[0],pa=p[1],pi=std::acos(-1.);
    const auto elastance=[&](double time){
        const double t=time==1.?0.:time;
        double a=0.;
        if(t<.2)a=.5*(1-std::cos(pi*t/.2));
        else if(t<.5)a=.5*(1+std::cos(pi*(t-.2)/.3));
        return .5+ea*a;
    };
    double A=1.,B=0.,last=0.;
    for(const auto& request:grid){
        const double h=request.end-last,den=1+h*elastance(request.end)*(1/r+1/rout);
        A/=den;B=(B+h*pa/r)/den;last=request.end;
    }
    const double v0=B/(1-A);double v=v0,transport=0.,interval=0.,pressure=0.;
    last=0.;
    for(std::size_t j=0;j<grid.size();++j){
        const double end=grid[j].end,h=end-last,E=elastance(end);
        v=(v+h*pa/r)/(1+h*E*(1/r+1/rout));
        const double I=h*(pa-E*v)/r;
        if(j==1)pressure=E*v;
        if(j==2)interval=I;
        transport+=I;last=end;
    }
    return {v0,.5*v0,pressure,interval,transport,v};
}
native::Config configuration(double ea,double rout){
    native::Config c;c.hr=60.;
    native::Node a;a.name="A";a.activation=native::Activation::pressure;a.pext=start[1];
    native::Node h;h.name="H";h.activation=native::Activation::cosine;h.ep=.5;h.ea=ea;
    h.vinit=4.;h.rise=.2;h.fall=.3;
    native::Node b;b.name="B";b.activation=native::Activation::pressure;
    native::Branch in;in.name="inlet";in.from="A";in.to="H";in.r=start[0];
    native::Branch out;out.name="outlet";out.from="H";out.to="B";out.r=rout;
    c.nodes={a,h,b};c.branches={in,out};return c;
}
std::vector<pc::Observation> observations(const Vector& y){
    using K=pc::ObservationKind;
    return {{K::initial,0,"V_H","mL",y[0],sigma[0]},
            {K::initial,0,"P_H","mmHg",y[1],sigma[1]},
            {K::endpoint,1,"P_H","mmHg",y[2],sigma[2]},
            {K::interval_transport,2,"inlet","mL",y[3],sigma[3]},
            {K::cycle_transport,0,"inlet","mL",y[4],sigma[4]},
            {K::endpoint,5,"V_H","mL",y[5],sigma[5]}};
}
pc::Model model(double ea,double rout,std::vector<pc::Observation> obs){
    const auto c=configuration(ea,rout);
    be::HybridNetwork net(c);const auto n=net.names().size(),v=net.dof("V_H");
    Matrix basis(n,Vector(1)),left(1,Vector(n));basis[v][0]=1.;left[0][v]=1.;
    return pc::Model(c,net.initial(),grid,basis,left,
                    {{be::BEParameterKind::resistance,"inlet"},
                     {be::BEParameterKind::prescribed_pressure,"A"}},std::move(obs));
}
void audit(std::ostream& raw,const std::string& name,const pc::Model& m,const Vector& p,
           double ea,double rout,const Vector& target){
    const auto e=m.evaluate(p);const auto y=oracle(p,ea,rout);
    gate(e.closure_error<1e-9&&e.adjoint_error<1e-9,"Periodic closure/adjoint");
    double error=0.;
    for(std::size_t i=0;i<y.size();++i){
        near(e.predicted[i],y[i],1e-8,"Independent periodic observation");
        for(std::size_t j=0;j<p.size();++j){
            // Two independently generated scalar oracle differences.
            for(double h:{1e-4,5e-5}){
                auto lo=p,hi=p;lo[j]-=h;hi[j]+=h;
                const auto a=oracle(lo,ea,rout),b=oracle(hi,ea,rout);
                const double fd=(b[i]-a[i])/(2*h*sigma[i]);
                near(e.jacobian[i][j],fd,2e-7*(1+std::abs(fd)),"Independent weighted periodic Jacobian");
                error=std::max(error,std::abs(e.jacobian[i][j]-fd)/(1+std::abs(fd)));
            }
        }
        raw<<name<<','<<i<<','<<p[0]<<','<<p[1]<<','<<ea<<','<<rout<<','<<e.predicted[i]<<','
           <<target[i]<<','<<sigma[i]<<','<<e.jacobian[i][0]<<','<<e.jacobian[i][1]<<'\n';
    }
    // Independently differentiate the entire *native* solve, not only the
    // closed form, at one step size. Includes the periodic initial condition.
    for(std::size_t j=0;j<p.size();++j){
        auto lo=p,hi=p;lo[j]-=1e-4;hi[j]+=1e-4;
        const auto a=m.evaluate(lo),b=m.evaluate(hi);
        for(std::size_t i=0;i<y.size();++i)
            near(e.jacobian[i][j],(b.residual[i]-a.residual[i])/2e-4,
                 3e-6*(1+std::abs(e.jacobian[i][j])),"Native periodic FD");
        near(e.adjoint_gradient[j],(b.objective-a.objective)/2e-4,
             3e-5*(1+std::abs(e.adjoint_gradient[j])),"Native periodic objective FD");
    }
    std::cout<<"PERIODIC_AUDIT case="<<name<<" closure="<<e.closure_error
             <<" adjoint_error="<<e.adjoint_error<<" reference_jac_error="<<error<<'\n';
}
}
int main(int argc,char** argv)try{
    if(argc!=2)throw std::invalid_argument("usage: test_periodic_inverse raw.csv");
    std::ofstream raw(argv[1]);gate(bool(raw),"Cannot open raw evidence");
    raw<<std::setprecision(17)<<"case,index,R,PA,Ea,Rout,predicted,target,sigma,dR,dPA\n";
    std::cout<<std::setprecision(17);
    const auto train_target=oracle(truth,.5,3.),hold_target=oracle(truth,.7,4.);
    const auto train=model(.5,3.,observations(train_target)),hold=model(.7,4.,observations(hold_target));
    audit(raw,"train_initial",train,start,.5,3.,train_target);
    const auto initial=train.evaluate(start),initial_hold=hold.evaluate(start);
    const opt::ParameterSpace space({{"R:inlet",1.,4.,opt::Scale::logarithmic},
                                    {"P:A",6.,16.,opt::Scale::linear}});
    opt::TrustOptions control;control.gradient_tolerance=1e-8;control.max_evaluations=80;
    control.max_iterations=80;control.cg_relative_tolerance=1e-3;
    const auto result=pc::fit(train,space,start,control);
    const auto final=train.evaluate(result.physical),held=hold.evaluate(result.physical);
    gate(result.optimizer.stop==opt::TrustStop::stationary,"Periodic optimizer not stationary");
    gate(result.optimizer.projected_gradient<=control.gradient_tolerance&&
         result.orbit_evaluations<=result.optimizer.evaluations&&result.orbit_evaluations<=80,
         "Periodic optimization budget or stationarity");
    for(std::size_t j=0;j<truth.size();++j)
        near(result.physical[j],truth[j],2e-6,"Periodic parameter recovery");
    gate(final.objective<1e-10&&held.objective<1e-10&&
         initial.objective>1.&&initial_hold.objective>1.,"Periodic train/holdout improvement");
    audit(raw,"train_final",train,result.physical,.5,3.,train_target);
    audit(raw,"holdout_final",hold,result.physical,.7,4.,hold_target);
    bool rejected=false;
    try{auto obs=observations(train_target);obs[0].unit="m3";(void)model(.5,3.,obs);}
    catch(const std::invalid_argument&){rejected=true;}
    gate(rejected,"Accepted wrong observation unit");
    rejected=false;
    try{auto obs=observations(train_target);obs[2].step=grid.size();(void)model(.5,3.,obs);}
    catch(const std::invalid_argument&){rejected=true;}
    gate(rejected,"Accepted missing phase sample");
    rejected=false;
    try{(void)pc::fit(train,opt::ParameterSpace({{"wrong",1.,4.},{"P:A",6.,16.}}),start,control);}
    catch(const std::invalid_argument&){rejected=true;}
    gate(rejected,"Accepted wrong parameter order");
    raw.close();gate(bool(raw),"Raw evidence write failed");
    std::cout<<"PERIODIC_INVERSE R="<<result.physical[0]<<" PA="<<result.physical[1]
             <<" initial="<<initial.objective<<" final="<<final.objective
             <<" holdout_initial="<<initial_hold.objective<<" holdout="<<held.objective
             <<" projected_gradient="<<result.optimizer.projected_gradient
             <<" orbit_evaluations="<<result.orbit_evaluations
             <<" actions="<<result.optimizer.actions<<" PASS\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
