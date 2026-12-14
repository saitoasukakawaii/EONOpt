#include "joint_periodic_inverse.hpp"
#include <eonopt/joint_information.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

namespace pc=eonopt::periodic_cardio;
namespace opt=eonopt;
namespace native=eon::cardio;
namespace be=eon::cardio::experimental;
using opt::Vector;
using opt::Matrix;

namespace {
void gate(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
void near(double a,double b,double tolerance,const char* what){
    if(!std::isfinite(a)||std::abs(a-b)>tolerance)throw std::runtime_error(what);
}
const std::vector<be::NativeRequest> grid{{.1,be::NativeRequestKind::smooth,"",""},
    {.2,be::NativeRequestKind::smooth,"",""},{.35,be::NativeRequestKind::smooth,"",""},
    {.5,be::NativeRequestKind::smooth,"",""},{.7,be::NativeRequestKind::smooth,"",""},
    {1.,be::NativeRequestKind::smooth,"",""}};
const Vector sigma{.2,.1,.2,.03,.1,.2},truth{2.3,11.4,8.7},initial{1.3,7.5,12.3};
struct Case {std::string name;double ea,rout;std::size_t pressure;double weight;opt::ExperimentRole role;};
const std::vector<Case> cases{{"training_a",.5,3.,1,1.,opt::ExperimentRole::training},
    {"training_b",.8,4.,2,.6,opt::ExperimentRole::training},
    {"holdout",.65,2.7,2,1.,opt::ExperimentRole::holdout}};
Vector oracle(const Vector& x,const Case& c){
    const double r=x[0],pa=x[c.pressure],pi=std::acos(-1.);
    const auto E=[&](double time){
        const double t=time==1.?0.:time;
        double a=0.;
        if(t<.2)a=.5*(1-std::cos(pi*t/.2));
        else if(t<.5)a=.5*(1+std::cos(pi*(t-.2)/.3));
        return .5+c.ea*a;
    };
    double A=1.,B=0.,last=0.;
    for(const auto& request:grid){
        const double h=request.end-last,den=1+h*E(request.end)*(1/r+1/c.rout);
        A/=den;B=(B+h*pa/r)/den;last=request.end;
    }
    const double v0=B/(1-A);double v=v0,p=0.,interval=0.,total=0.;last=0.;
    for(std::size_t j=0;j<grid.size();++j){
        const double t=grid[j].end,h=t-last;
        v=(v+h*pa/r)/(1+h*E(t)*(1/r+1/c.rout));
        const double I=h*(pa-E(t)*v)/r;
        if(j==1)p=E(t)*v;
        if(j==2)interval=I;
        total+=I;last=t;
    }
    return {v0,.5*v0,p,interval,total,v};
}
pc::Model make_model(const Case& c,bool prospective=false){
    native::Config cfg;cfg.hr=60.;
    native::Node a;a.name="A";a.activation=native::Activation::pressure;a.pext=initial[c.pressure];
    native::Node h;h.name="H";h.activation=native::Activation::cosine;h.ep=.5;h.ea=c.ea;
    h.vinit=4.;h.rise=.2;h.fall=.3;
    native::Node b;b.name="B";b.activation=native::Activation::pressure;
    native::Branch in;in.name="inlet";in.from="A";in.to="H";in.r=initial[0];
    native::Branch out;out.name="outlet";out.from="H";out.to="B";out.r=c.rout;
    cfg.nodes={a,h,b};cfg.branches={in,out};
    be::HybridNetwork net(cfg);
    const auto n=net.names().size(),v=net.dof("V_H");
    Matrix basis(n,Vector(1)),left(1,Vector(n));basis[v][0]=1.;left[0][v]=1.;
    const auto y=prospective?Vector(sigma.size(),0.):oracle(truth,c);using K=pc::ObservationKind;
    std::vector<pc::Observation> obs{{K::initial,0,"V_H","mL",y[0],sigma[0]},
        {K::initial,0,"P_H","mmHg",y[1],sigma[1]},
        {K::endpoint,1,"P_H","mmHg",y[2],sigma[2]},
        {K::interval_transport,2,"inlet","mL",y[3],sigma[3]},
        {K::cycle_transport,0,"inlet","mL",y[4],sigma[4]},
        {K::endpoint,5,"V_H","mL",y[5],sigma[5]}};
    return pc::Model(cfg,net.initial(),grid,basis,left,
        {{be::BEParameterKind::resistance,"inlet"},{be::BEParameterKind::prescribed_pressure,"A"}},std::move(obs));
}
Vector reference_residual(const Vector& x,opt::ExperimentRole role){
    Vector out;
    for(const auto& c:cases)if(c.role==role){
        const auto y=oracle(x,c),target=oracle(truth,c);
        for(std::size_t i=0;i<y.size();++i)out.push_back(std::sqrt(c.weight)*(y[i]-target[i])/sigma[i]);
    }
    return out;
}
double verify_actions(const opt::ScaledJointProblem& p,const Vector& physical,
        const opt::JointLinearization& lin){
    const auto z=p.space().normalize(physical);
    const auto expected=reference_residual(physical,opt::ExperimentRole::training);
    const auto r=lin.residual();
    gate(r.size()==expected.size(),"joint residual count");
    for(std::size_t i=0;i<r.size();++i)near(r[i],expected[i],1e-7,"independent joint residual");
    double error=0.;
    for(std::size_t j=0;j<z.size();++j){
        Vector v(z.size());v[j]=1.;const auto actual=lin.apply(v);
        for(double eps:{1e-5,5e-6}){
            auto lo=z,hi=z;lo[j]-=eps;hi[j]+=eps;
            const auto a=reference_residual(p.space().denormalize(lo),opt::ExperimentRole::training);
            const auto b=reference_residual(p.space().denormalize(hi),opt::ExperimentRole::training);
            for(std::size_t i=0;i<a.size();++i){
                const double fd=(b[i]-a[i])/(2*eps);
                error=std::max(error,std::abs(actual[i]-fd)/(1+std::abs(fd)));
            }
        }
    }
    gate(error<2e-7,"joint unit Jacobian independent FD");
    const Vector v{.2,-.3,.4};Vector w(lin.rows(),.7);
    near(opt::trust_detail::dot(lin.apply(v),w),opt::trust_detail::dot(v,lin.transpose(w)),1e-9,
         "joint transpose identity");
    return error;
}
}
int main(int argc,char** argv)try{
    gate(argc==3,"usage: test_joint_periodic_inverse report.csv rows.csv");
    std::size_t training_calls=0,holdout_calls=0;
    std::vector<opt::JointExperiment> experiments;
    for(const auto& c:cases){
        auto e=pc::bind_periodic(c.name,c.role,make_model(c),
                                 {{"R:inlet",0},{"P:A",c.pressure}},sigma.size(),c.weight);
        auto callback=std::move(e.evaluate);
        e.evaluate=[callback=std::move(callback),role=c.role,&training_calls,&holdout_calls](const Vector& x){
            if(role==opt::ExperimentRole::training)++training_calls;else ++holdout_calls;
            return callback(x);
        };
        experiments.push_back(std::move(e));
    }
    opt::ParameterSpace space({{"shared_R",1.,4.,opt::Scale::logarithmic},
                               {"pressure_a",6.,16.},{"pressure_b",6.,16.}});
    const opt::ScaledJointProblem p(space,std::move(experiments));
    const auto start=p.linearize_physical(initial,opt::ExperimentRole::training);
    const auto before=training_calls;
    const double initial_error=verify_actions(p,initial,start);
    gate(training_calls==before&&holdout_calls==0,"actions invoked a physical model");
    opt::TrustOptions control;control.gradient_tolerance=1e-8;
    control.max_evaluations=80;control.max_iterations=80;control.cg_relative_tolerance=1e-3;
    const auto fit=opt::fit_scaled_joint(p,initial,160,control);
    gate(fit.fit.optimizer.stop==opt::TrustStop::stationary&&fit.fit.optimizer.projected_gradient<=1e-8,
         "joint periodic inverse stationarity");
    gate(training_calls-before==fit.fit.model_evaluations&&fit.fit.model_evaluations<=160&&holdout_calls==0,
         "joint periodic budget/holdout isolation");
    for(std::size_t j=0;j<truth.size();++j)near(fit.physical[j],truth[j],2e-6,"joint periodic parameter recovery");
    const auto final=p.linearize_physical(fit.physical,opt::ExperimentRole::training);
    const double final_error=verify_actions(p,fit.physical,final);
    const auto before_information=training_calls;
    std::vector<bool> active;
    for(double u:fit.fit.optimizer.x)active.push_back(u<=1e-8||u>=1.-1e-8);
    const auto information=opt::joint_information(final,{},space.physical_per_unit(fit.fit.optimizer.x),active);
    gate(information.data_rank.rank==truth.size()&&information.augmented_rank.rank==truth.size()&&
         information.status==opt::CovarianceStatus::available&&information.inverse_error<1e-7,
         "joint periodic local information");
    gate(training_calls==before_information&&holdout_calls==0,"information invoked native solves");
    for(double sd:information.physical_standard_deviation)gate(std::isfinite(sd)&&sd>0.,"invalid physical SD");

    // Prospective scenarios are distinct from training and holdout.
    // No acquired response is used in the proposed information update.
    const std::vector<Case> proposed{{"prospective_a",.3,2.,1,1.,opt::ExperimentRole::training},
        {"prospective_b",1.1,5.,2,1.,opt::ExperimentRole::training},
        {"prospective_c",.9,2.2,1,1.,opt::ExperimentRole::training}};
    const std::vector<std::size_t> costs{2,1,1};
    std::size_t prospective_calls=0;
    std::vector<opt::ProspectiveExperiment> candidates;
    for(std::size_t i=0;i<proposed.size();++i){
        const auto& c=proposed[i];
        auto spec=pc::bind_periodic_prospective(c.name,make_model(c,true),
                {{"R:inlet",0},{"P:A",c.pressure}},sigma.size(),costs[i],c.weight);
        auto callback=std::move(spec.evaluate);
        spec.evaluate=[callback=std::move(callback),&prospective_calls](const Vector& x){
            ++prospective_calls;return callback(x);
        };
        candidates.push_back(std::move(spec));
    }
    const auto blocks=opt::prospective_blocks(space,fit.physical,final,candidates,{"holdout"},3);
    gate(blocks.model_calls==3&&prospective_calls==3&&training_calls==before_information&&holdout_calls==0,
         "Prospective evaluation accounting");
    // Independent scalar recurrence differences in unit coordinates.
    double design_fd_error=0.;
    std::vector<opt::ExperimentCandidate> reference_candidates;
    for(std::size_t i=0;i<proposed.size();++i){
        Matrix j(sigma.size(),Vector(truth.size()));
        for(std::size_t k=0;k<truth.size();++k){
            for(double eps:{1e-5,5e-6}){
                auto lo=fit.fit.optimizer.x,hi=fit.fit.optimizer.x;lo[k]-=eps;hi[k]+=eps;
                const auto a=oracle(space.denormalize(lo),proposed[i]);
                const auto b=oracle(space.denormalize(hi),proposed[i]);
                for(std::size_t r=0;r<sigma.size();++r){
                    const double fd=(b[r]-a[r])/(2*eps*sigma[r]);
                    j[r][k]=fd;
                    design_fd_error=std::max(design_fd_error,
                        std::abs(fd-blocks.candidates[i].jacobian[r][k])/(1+std::abs(fd)));
                }
            }
        }
        reference_candidates.push_back({proposed[i].name,std::move(j),costs[i]});
    }
    gate(design_fd_error<2e-7,"Prospective native derivative oracle");
    opt::ExperimentDesignOptions design_control;design_control.budget=2;design_control.max_selected=2;
    const auto design=opt::greedy_experiment_design(blocks.baseline,blocks.candidates,{},design_control);
    const auto ref_design=opt::greedy_experiment_design(blocks.baseline,reference_candidates,{},design_control);
    gate(design.selected.size()==2&&ref_design.selected.size()==2&&design.spent==2&&
         design.selected[0].index==1&&design.selected[1].index==2,"Prospective selected conditions");
    for(std::size_t i=0;i<design.selected.size();++i){
        gate(design.selected[i].index==ref_design.selected[i].index&&design.selected[i].logdet_gain&&
             ref_design.selected[i].logdet_gain,"Prospective reference selection");
        near(*design.selected[i].logdet_gain,*ref_design.selected[i].logdet_gain,2e-7,"Prospective reference gain");
    }
    const auto planned=opt::local_information(opt::planned_information_rows(blocks,design),
                         {},space.physical_per_unit(fit.fit.optimizer.x),active);
    gate(planned.status==opt::CovarianceStatus::available&&planned.data_rank.rank==truth.size(),
         "Prospective planned covariance");
    const Vector reference_sd{.24875310,.58931534,.33092431};
    for(std::size_t i=0;i<truth.size();++i){
        near(planned.physical_standard_deviation[i],reference_sd[i],2e-6,"Prospective reference SD");
        gate(planned.physical_standard_deviation[i]<information.physical_standard_deviation[i],
             "Prospective information improvement");
    }
    gate(prospective_calls==3&&training_calls==before_information&&holdout_calls==0,
         "Design scoring invoked model or holdout");
    const auto held=p.linearize_physical(fit.physical,opt::ExperimentRole::holdout);
    const auto held_start=p.linearize_physical(initial,opt::ExperimentRole::holdout);
    gate(holdout_calls==2&&start.value()>1.&&held_start.value()>1.&&final.value()<1e-10&&held.value()<1e-10,
         "joint periodic train/holdout improvement");
    const auto ref_held=reference_residual(fit.physical,opt::ExperimentRole::holdout);
    const auto actual_held=held.residual();
    gate(actual_held.size()==ref_held.size(),"holdout residual count");
    for(std::size_t i=0;i<ref_held.size();++i)near(actual_held[i],ref_held[i],1e-7,"independent heldout");
    // Export the already evaluated snapshots. No additional native model
    // calls and no synthetic residual for a prospective observation.
    std::ofstream rows(argv[2]);gate(bool(rows),"Cannot write joint periodic rows");
    rows<<std::setprecision(17)<<"case,index,weighted_residual,j_R,j_PA,j_PB\n";
    const auto write_rows=[&](const std::string& name,const Matrix& jac,const Vector* residual){
        gate(!residual||residual->size()==jac.size(),"Evidence residual layout");
        for(std::size_t i=0;i<jac.size();++i){
            gate(jac[i].size()==truth.size(),"Evidence Jacobian layout");
            rows<<name<<','<<i<<',';
            if(residual)rows<<(*residual)[i];
            for(double v:jac[i])rows<<','<<v;
            rows<<'\n';
        }
    };
    const auto write_snapshot=[&](const std::string& name,const opt::JointLinearization& lin){
        Matrix jac(lin.rows(),Vector(truth.size()));
        for(std::size_t j=0;j<truth.size();++j){
            Vector direction(truth.size());direction[j]=1.;
            const auto col=lin.apply(direction);
            for(std::size_t i=0;i<lin.rows();++i)jac[i][j]=col[i];
        }
        const auto residual=lin.residual();
        write_rows(name,jac,&residual);
    };
    write_snapshot("train_initial",start);write_snapshot("train_final",final);
    write_snapshot("holdout_initial",held_start);write_snapshot("holdout_final",held);
    for(const auto& candidate:blocks.candidates)write_rows(candidate.name,candidate.jacobian,nullptr);
    rows.close();gate(bool(rows),"Joint periodic evidence rows write failure");
    std::ofstream raw(argv[1]);gate(bool(raw),"Cannot write joint periodic report");
    raw<<std::setprecision(17)<<"parameter,initial,truth,recovered\n";
    for(std::size_t j=0;j<truth.size();++j)
        raw<<space.parameters()[j].name<<','<<initial[j]<<','<<truth[j]<<','<<fit.physical[j]<<'\n';
    raw<<"metric,value\ntraining_initial,"<<start.value()<<"\ntraining_final,"<<final.value()
       <<"\nholdout_initial,"<<held_start.value()<<"\nholdout_final,"<<held.value()
       <<"\nprojected_gradient,"<<fit.fit.optimizer.projected_gradient
       <<"\ntraining_model_calls,"<<fit.fit.model_evaluations
       <<"\nmax_scaled_jacobian_error,"<<std::max(initial_error,final_error)<<'\n';
    raw<<"information_data_rank,"<<information.data_rank.rank
       <<"\ninformation_augmented_rank,"<<information.augmented_rank.rank
       <<"\ninformation_inverse_error,"<<information.inverse_error<<'\n';
    for(std::size_t i=0;i<truth.size();++i){
        raw<<"physical_sd_"<<i<<','<<information.physical_standard_deviation[i]<<'\n';
        for(std::size_t j=0;j<truth.size();++j)
            raw<<"physical_cov_"<<i<<'_'<<j<<','<<information.physical_covariance[i][j]<<'\n';
    }
    raw<<"prospective_model_calls,"<<prospective_calls<<"\nprospective_spent,"<<design.spent
       <<"\nprospective_max_scaled_jacobian_error,"<<design_fd_error<<'\n';
    for(std::size_t i=0;i<design.selected.size();++i){
        gate(design.selected[i].logdet_gain.has_value(),"Expected full-rank information gain");
        raw<<"prospective_selected_"<<i<<','<<proposed[design.selected[i].index].name<<'\n';
        raw<<"prospective_gain_"<<i<<','<<*design.selected[i].logdet_gain<<'\n';
    }
    for(std::size_t i=0;i<truth.size();++i){
        raw<<"prospective_physical_sd_"<<i<<','<<planned.physical_standard_deviation[i]<<'\n';
        for(std::size_t j=0;j<truth.size();++j)
            raw<<"prospective_physical_cov_"<<i<<'_'<<j<<','<<planned.physical_covariance[i][j]<<'\n';
    }
    std::cout<<std::setprecision(17)<<"EOPT_PROSPECTIVE selected "<<design.selected[0].index<<','
             <<design.selected[1].index<<" calls "<<prospective_calls<<" cost "<<design.spent
             <<" max_fd "<<design_fd_error<<" planned_sd "<<planned.physical_standard_deviation[0]<<','
             <<planned.physical_standard_deviation[1]<<','<<planned.physical_standard_deviation[2]<<'\n';
    raw.close();gate(bool(raw),"Joint periodic report write failure");
    std::cout<<std::setprecision(17)<<"EOPT_NATIVE_JOINT R="<<fit.physical[0]<<" PA="<<fit.physical[1]
             <<" PB="<<fit.physical[2]<<" initial="<<start.value()<<" final="<<final.value()
             <<" heldout="<<held.value()<<" gradient="<<fit.fit.optimizer.projected_gradient
             <<" calls="<<fit.fit.model_evaluations<<" PASS\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
