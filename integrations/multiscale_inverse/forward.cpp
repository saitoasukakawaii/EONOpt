#include <eoncardiocoupling/cardio0d_adapter.hpp>
#include <eoncardiocoupling/cardio1d_adapter.hpp>
#include <eoncardiocoupling/eonsim_fsi_adapter.hpp>
#include <eonsim/fsi_domains.hpp>
#include <yaml-cpp/yaml.h>
#include <petscsys.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>

using namespace eon::cardio::coupling;
namespace fs=std::filesystem;
namespace {
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
eon::cardio::Config circulation(double r,double head){
    using namespace eon::cardio;
    Config c;
    auto port=[](const char* name,double p){
        Node n;n.name=name;n.activation=Activation::pressure;n.pext=p/pa_per_mmhg;return n;
    };
    auto store=[](const char* name,double p){
        Node n;n.name=name;n.ep=2e-5;n.v0=1000.;n.vinit=n.v0+p/(pa_per_mmhg*n.ep);return n;
    };
    auto branch=[](const char* name,const char* from,const char* to,double R){
        Branch b;b.name=name;b.from=from;b.to=to;b.r=R;return b;
    };
    c.nodes={port("A",head),port("V",.10),store("high",head),store("low",.10)};
    c.branches={branch("proximal","high","A",r*1e-5),branch("distal","V","low",1e-5),
                branch("internal_return","low","high",1e-4)};
    return c;
}
auto artery(double e){
    auto yaml=YAML::Load(R"(
blood: {rho: 1, mu: 1, sigma: 0.5}
solver: {Period: 0.8, Ccfl: 0.5}
network:
  - {label: native_artery, sn: 1, tn: 2, L: 0.3, M: 12, R0: 0.25, E: 100, h0: 0.05, Pd: 0.15, inlet: external, outletType: external}
)");
    yaml["network"][0]["E"]=100.*e;
    return std::make_unique<eon::cardio1d::CoupledNetwork>(yaml);
}
void run(MPI_Comm comm,int rank,int size,const fs::path& file,const fs::path& root,const fs::path& parameter_file,double head,bool replay){
    // The parameter file is staged by eonopt_run. Never restore a candidate
    // created at another parameter value. Each forward call starts at t=0.
    const auto p=YAML::LoadFile(parameter_file.string());
    require(p.IsMap()&&p.size()==(replay?15u:3u),"expected three factors and, only in replay mode, twelve pressures");
    const double r=p["R0D"].as<double>(),e1=p["E1D"].as<double>(),e3=p["E3D"].as<double>();
    for(double v:{r,e1,e3})require(std::isfinite(v)&&v>=.7&&v<=1.4,"out-of-range parameter factor");
    require(std::isfinite(head)&&head>=.2&&head<=.4,"unsupported synthetic initial head");
    auto cfg=eonsim::read_config(file);
    require(cfg.fsi.density==1.&&cfg.fsi.viscosity==1.,"unexpected synthetic FSI fixture");
    cfg.fsi.young*=e3;
    int ready=1;
    if(rank==0)try{
        require(fs::create_directories(root),"forward workspace must be fresh");
        const auto full=eonsim::read_fsi_domains(cfg.mesh,cfg.fsi.domains);
        eonsim::prepare_partitions(full,size,root/"partition");
    }catch(...){ready=0;}
    MPI_Bcast(&ready,1,MPI_INT,0,comm);require(ready==1,"partition failed");
    auto mesh=std::make_shared<const eonsim::MeshPartition>(eonsim::read_partition(root/"partition",rank,size));
    Vector responses,junction_history;
    Vector imposed;
    if(replay)for(int k=0;k<12;++k){const double q=p["pressure_"+std::to_string(k)].as<double>();require(std::isfinite(q),"nonfinite replay pressure");imposed.push_back(q);}
    double max_ledger=0.,max_junction=0.,max_drift=0.,total_budget=0.;
    {
        std::vector<std::unique_ptr<Model>> m;
        m.push_back(std::make_unique<Cardio0DAdapter>(circulation(r,head),std::vector<std::string>{"A","V"},.001));
        auto vessel=artery(e1);
        require(vessel->ports().size()==2&&vessel->ports()[0].node==1&&vessel->ports()[1].node==2,"native 1D port order");
        m.push_back(std::make_unique<Cardio1DAdapter>(std::move(vessel)));
        m.push_back(std::make_unique<EonSimFsiAdapter>(comm,mesh,cfg,std::vector<int>{1,7},root/"trials"));
        std::unique_ptr<Coupler> c;
        if(!replay)c=std::make_unique<Coupler>(std::move(m),std::vector<Junction>{{"A",{{0,0},{1,0}},head},{"interface",{{1,1},{2,0}},.15},{"V",{{2,1},{0,1}},.10}});
        auto model=[&](std::size_t i)->const Model&{return c?c->model(i):*m.at(i);};
        Options o;o.pressure_scale_pa=1.;o.flow_scale_m3_s=.01;o.abs_flow_tol=1e-10;o.rel_flow_tol=1e-8;
        o.fd_relative_step=1e-5;o.parallel_models=1;
        auto one=[&]()->const Cardio1DAdapter&{return dynamic_cast<const Cardio1DAdapter&>(model(1));};
        auto zero=[&]()->const Cardio0DAdapter&{return dynamic_cast<const Cardio0DAdapter&>(model(0));};
        const double v1=one().network().volume();double v3=0.,last=0.,time=0.;int k=0;
        for(double h:{.004,.003,.004,.003}){
            const double before0=zero().storage_change_m3(),before1=one().network().volume();
            StepReport s{};
            if(c)s=c->step(h,o);
            else{
                // Prescribe all interface pressure unknowns. Do not perform
                // coupling Newton here: the nonzero signed junction balances
                // are the reduced history residual R(q,p) for differentiation.
                s.start_s=time;s.end_s=time+h;
                s.pressure_pa=Vector(imposed.begin()+3*k,imposed.begin()+3*k+3);
                const auto& q=s.pressure_pa;
                auto held=[&](std::size_t i,Vector p){return m[i]->advance_waveform(time,h,{p,p,Waveform::held});};
                s.inward_volume_m3={held(0,{q[0],q[2]}),held(1,{q[0],q[1]}),held(2,{q[1],q[2]})};
                const auto& v=s.inward_volume_m3;
                s.junction_volume_residual_m3={v[0][0]+v[1][0],v[1][1]+v[2][0],v[2][1]+v[0][1]};
            }
            require(s.start_s==time&&s.end_s==time+h,"accepted/replayed macro window clock");
            time=s.end_s;
            const auto& f=dynamic_cast<const EonSimFsiAdapter&>(model(2));
            const auto& x=f.exchanges();
            require(x.size()==2&&x[0].volume_before_m3==x[1].volume_before_m3&&x[0].volume_after_m3==x[1].volume_after_m3,"FSI inventory shape");
            if(k==0){v3=x[0].volume_before_m3;last=v3;}
            require(last==x[0].volume_before_m3&&f.time_s()==time&&one().network().time()==time,"native time/history continuity");
            require(zero().other_external_inward_m3()==0.,"closed ring external mass");
            const std::array<double,3> before{before0,before1,last},after{zero().storage_change_m3(),one().network().volume(),x[0].volume_after_m3};
            for(double j:s.junction_volume_residual_m3){
                require(std::isfinite(j)&&(replay||std::abs(j)<1e-10),"junction mass");max_junction=std::max(max_junction,std::abs(j));total_budget+=std::abs(j);junction_history.push_back(j);
            }
            for(std::size_t i=0;i<3;++i){
                const auto& v=s.inward_volume_m3.at(i);require(v.size()==2,"two port domain");
                const double net=v[0]+v[1],budget=i==2?5e-7+.03*std::abs(net):1e-12;
                const double residual=std::abs(after[i]-before[i]-net);
                require(residual<budget,"native domain mass");max_ledger=std::max(max_ledger,residual);total_budget+=budget;
            }
            for(std::size_t i=0;i<2;++i){
                require(s.inward_volume_m3[2][i]==-x[i].outward_volume_m3,"FSI sign");
                require(std::abs(x[i].outward_pressure_work_j+x[i].pressure_pa*s.inward_volume_m3[2][i])<1e-12,"FSI work");
            }
            last=after[2];const double drift=after[0]+after[1]-v1+last-v3;
            require(std::abs(drift)<total_budget,"closed inventory budget");max_drift=std::max(max_drift,std::abs(drift));
            // Nine observable channels per window; cumulative storage change
            // is a separate physical observation, not a repeated port sum.
            responses.insert(responses.end(),s.pressure_pa.begin(),s.pressure_pa.end());
            for(std::size_t i:{1u,2u})for(double z:s.inward_volume_m3[i])responses.push_back(z);
            responses.push_back(after[1]-v1);responses.push_back(last-v3);
            ++k;
        }
    }
    require(responses.size()==36&&junction_history.size()==12&&std::all_of(responses.begin(),responses.end(),[](double x){return std::isfinite(x);}),"invalid observation vector");
    if(replay)responses.insert(responses.end(),junction_history.begin(),junction_history.end());
    // The native adapter retains many immutable trial checkpoints. Keep the
    // final observation and ledger receipt; discard only these private
    // evaluation-local scratch checkpoints after every rank is done.
    MPI_Barrier(comm);
    if(rank==0){
        std::ofstream out("responses.json");
        out<<std::setprecision(17)<<"{\"responses\":[";
        for(std::size_t i=0;i<responses.size();++i)out<<(i?",":"")<<responses[i];
        out<<"],\"max_domain_residual_m3\":"<<max_ledger<<",\"max_junction_residual_m3\":"<<max_junction
           <<",\"max_inventory_drift_m3\":"<<max_drift<<",\"inventory_budget_m3\":"<<total_budget<<"}\n";
        out.close();require(bool(out),"response write failed");
        fs::remove_all(root/"trials");
        std::cout<<std::setprecision(17)<<(replay?"NATIVE_MULTISCALE_REPLAY ranks=":"NATIVE_MULTISCALE_FORWARD ranks=")<<size<<" observations="<<responses.size()<<" max_mass="<<max_ledger
                 <<" junction="<<max_junction<<" drift="<<max_drift<<" PASS\n";
    }
    MPI_Barrier(comm);
}
}
int main(int argc,char** argv){
    if(argc!=5&&(argc!=6||std::string(argv[5])!="replay")){std::cerr<<"usage: eonopt_multiscale_forward CASE FRESH_WORK PARAMETERS.json HEAD_PA [replay]\n";return 2;}
    const bool replay=argc==6;
    const fs::path file=fs::absolute(argv[1]),root=fs::absolute(argv[2]),parameters=fs::absolute(argv[3]);
    const double head=std::stod(argv[4]);
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 2;
    auto comm=PETSC_COMM_WORLD;int rank,size;MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&size);
    try{run(comm,rank,size,file,root,parameters,head,replay);}
    catch(const std::exception& e){std::cerr<<"rank "<<rank<<": "<<e.what()<<'\n';MPI_Abort(comm,1);return 1;}
    return PetscFinalize()?1:0;
}
