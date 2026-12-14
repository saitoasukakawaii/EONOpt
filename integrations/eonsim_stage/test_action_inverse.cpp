#include "action_fixture.hpp"
#include <eonopt/hpc_backends.hpp>
using namespace action_fixture;
namespace {
struct Calibration {
    MPI_Comm comm;
    const MeshPartition& mesh;
    Config config;
    fs::path root;
    V weight,mask;
    std::array<double,2> lo{85.,.65},hi{165.,1.2};
    bool regenerate=false;
    std::size_t evaluations=0,gradient_calls=0,recomputed=0;
    PetscInt sensors=0;
    double max_true_residual=0,forward_seconds=0,reverse_seconds=0;
    std::vector<double> physical(const std::vector<double>& z)const{
        gate(z.size()==2,"normalized parameter dimension");return {lo[0]+(hi[0]-lo[0])*z[0],hi[1]==lo[1]?lo[1]:lo[1]+(hi[1]-lo[1])*z[1]};}
    void observations(){
        auto dir=root/"observations";fresh_directory(comm,dir);
        solve_fsi_history_actions(comm,mesh,config,[&](const FsiStageLinearizationView& v){
            shell_gate(v);
            if(!weight.get()){
                weight=duplicate(v.stage);mask=duplicate(v.stage);
                gate(v.layout.owned_semantics.size()==static_cast<std::size_t>(v.layout.owned),"missing semantic sensor identities");
                PetscScalar* w,*m;EONSIM_PETSC(VecGetArray(weight.get(),&w));EONSIM_PETSC(VecGetArray(mask.get(),&m));
                PetscInt counts[3]{},global[3]{};
                for(PetscInt i=0;i<v.layout.owned;++i){
                    const auto& key=v.layout.owned_semantics[i];
                    const bool pressure=key.domain==DofDomain::fluid&&key.quantity==DofQuantity::pressure;
                    const bool fluid=key.domain==DofDomain::fluid&&key.quantity==DofQuantity::velocity;
                    const bool solid=key.domain==DofDomain::solid&&key.quantity==DofQuantity::velocity;
                    bool selected=key.kind==DofEntity::vertex&&(pressure||fluid||solid)&&((key.entity+key.component)%3==0);
                    double scale=pressure?1.:.035;
                    m[i]=selected?1.:0.;w[i]=selected?1/(scale*scale):0.;
                    if(selected)++counts[pressure?0:fluid?1:2];
                }
                EONSIM_PETSC(VecRestoreArray(mask.get(),&m));EONSIM_PETSC(VecRestoreArray(weight.get(),&w));
                MPI_Allreduce(counts,global,3,MPIU_INT,MPI_SUM,comm);
                sensors=global[0]+global[1]+global[2];
                gate(global[0]>0&&global[1]>0&&global[2]>0,"sensor plan must observe fluid pressure and fluid/solid velocities");
                EONSIM_PETSC(VecScale(weight.get(),1./(3*sensors)));
                EONSIM_PETSC(PetscPrintf(comm,"FSI_SENSORS pressure=%d fluid_velocity=%d solid_velocity=%d selected=%d reduced=%lld\n",
                    (int)global[0],(int)global[1],(int)global[2],(int)sensors,(long long)v.layout.global));
            }
            auto clean=duplicate(v.stage);EONSIM_PETSC(VecPointwiseMult(clean.get(),mask.get(),v.stage));
            save(clean.get(),dir/("clean-"+std::to_string(v.step)+".vec"));
            auto noisy=duplicate(clean.get(),true);
            const PetscScalar* m;PetscScalar* x;EONSIM_PETSC(VecGetArrayRead(mask.get(),&m));EONSIM_PETSC(VecGetArray(noisy.get(),&x));
            for(PetscInt i=0;i<v.layout.owned;++i)if(m[i]){
                const auto& key=v.layout.owned_semantics[i];double scale=key.quantity==DofQuantity::pressure?1.:.035;
                // Fixed bounded deterministic noise, indexed by physical identity,
                // not MPI row ordering. No stochastic changes across evaluations.
                x[i]+=2e-5*scale*std::sin(.73*key.entity+.41*key.component+.29*v.step+int(key.domain));
            }
            EONSIM_PETSC(VecRestoreArray(noisy.get(),&x));EONSIM_PETSC(VecRestoreArrayRead(mask.get(),&m));
            save(noisy.get(),dir/("noisy-"+std::to_string(v.step)+".vec"));
        });
    }
    double cost(const FsiStageLinearizationView& v,Vec jq,Vec jh){
        // Train on odd steps only. Even steps are held out and not used
        // by the optimizer. Model observations are sparse physical DOFs.
        if(jh)EONSIM_PETSC(VecSet(jh,0));
        if(v.step%2==0){if(jq)EONSIM_PETSC(VecSet(jq,0));return 0.;}
        auto target=read(v.stage,root/"observations"/("noisy-"+std::to_string(v.step)+".vec"));
        auto residual=duplicate(v.stage),gradient=duplicate(v.stage);
        EONSIM_PETSC(VecWAXPY(residual.get(),-1.,target.get(),v.stage));
        EONSIM_PETSC(VecPointwiseMult(gradient.get(),weight.get(),residual.get()));
        if(jq)EONSIM_PETSC(VecCopy(gradient.get(),jq));
        return .5*dot(residual.get(),gradient.get());
    }
    double evaluate(const std::vector<double>& z,Vec g){
        auto p=physical(z);auto c=config;c.fsi.young=p[0];c.fsi.pressure=p[1];
        auto work=root/("eval-"+std::to_string(++evaluations));
        auto result=run(comm,mesh,c,work,2,[&](const FsiStageLinearizationView& v,Vec jq,Vec jh){return cost(v,jq,jh);},{0,0,0},g!=nullptr,false,{},regenerate);
        gate(result.steps==6,"inverse accepted schedule differs");
        if(g){
            auto raw=gather_parameters(result.gradient.get());
            fill(g,{raw[0]*(hi[0]-lo[0]),raw[2]*(hi[1]-lo[1])});++gradient_calls;recomputed+=result.recomputed;
            max_true_residual=std::max(max_true_residual,(double)result.linear.max_relative_residual);
        }
        forward_seconds+=result.forward_seconds;reverse_seconds+=result.reverse_seconds;return result.value;
    }
    static PetscErrorCode callback(Tao,Vec x,PetscReal* f,Vec g,void* raw){
        PetscFunctionBeginUser;auto& a=*static_cast<Calibration*>(raw);
        try{*f=a.evaluate(gather_parameters(x),g);}catch(const std::exception& e){SETERRQ(a.comm,PETSC_ERR_LIB,"%s",e.what());}
        catch(...){SETERRQ(a.comm,PETSC_ERR_LIB,"local action FSI inverse failed");}
        PetscFunctionReturn(0);
    }
    double held_out(const std::vector<double>& z){
        auto p=physical(z);auto c=config;c.fsi.young=p[0];c.fsi.pressure=p[1];double err=0,truth=0;int n=0;
        solve_fsi_history_actions(comm,mesh,c,[&](const FsiStageLinearizationView& v){
            if(v.step%2==0){
                auto clean=read(v.stage,root/"observations"/("clean-"+std::to_string(v.step)+".vec"));
                auto d=duplicate(v.stage),w=duplicate(v.stage);EONSIM_PETSC(VecWAXPY(d.get(),-1.,clean.get(),v.stage));
                EONSIM_PETSC(VecPointwiseMult(w.get(),weight.get(),d.get()));err+=dot(d.get(),w.get());
                EONSIM_PETSC(VecPointwiseMult(w.get(),weight.get(),clean.get()));truth+=dot(clean.get(),w.get());++n;
            }
        });
        gate(n==3&&truth>0,"empty held out data");return std::sqrt(err/truth);
    }
};
void verify(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root,bool regenerate){
    Calibration inverse{comm,mesh,c,root};inverse.regenerate=regenerate;inverse.observations();
    V x;EONSIM_PETSC(VecCreateMPI(comm,PETSC_DECIDE,2,x.put()));auto lower=duplicate(x.get()),upper=duplicate(x.get()),g=duplicate(x.get());
    EONSIM_PETSC(VecSet(upper.get(),1.));
    std::vector<double> start{.19,.82};fill(x.get(),start);
    double initial=inverse.evaluate(start,g.get());auto gradient=gather_parameters(g.get());double max_fd=0;
    for(int j=0;j<2;++j){auto a=start,b=start;a[j]+=1e-5;b[j]-=1e-5;
        double fd=(inverse.evaluate(a,nullptr)-inverse.evaluate(b,nullptr))/2e-5;
        max_fd=std::max(max_fd,std::abs(fd-gradient[j])/std::max(1e-8,std::abs(fd)));}
    gate(max_fd<5e-5,"noisy inverse independent full nonlinear FD");
    auto opt=eonopt::optimize_tao(x.get(),lower.get(),upper.get(),Calibration::callback,&inverse,100,60);
    auto z=gather_parameters(x.get()),p=inverse.physical(z);
    double E=std::abs(p[0]-c.fsi.young)/c.fsi.young,P=std::abs(p[1]-c.fsi.pressure)/c.fsi.pressure;
    double held=inverse.held_out(z);
    int ranks;MPI_Comm_size(comm,&ranks);
    EONSIM_PETSC(PetscPrintf(comm,"FSI_NOISY_ACTION_INVERSE ranks=%d cells=%lld sensors=%d true_E=%.17g E=%.17g true_P=%.17g P=%.17g E_error=%.17g P_error=%.17g heldout=%.17g J0=%.17g J=%.17g gradient_fd=%.17g reason=%d iterations=%d evaluations=%d gradient_calls=%d recomputed=%d max_true_residual=%.17g forward_seconds=%.17g reverse_seconds=%.17g\n",
        ranks,(long long)mesh.global_cells,(int)inverse.sensors,c.fsi.young,p[0],c.fsi.pressure,p[1],E,P,held,initial,(double)opt.objective,max_fd,
        (int)opt.reason,(int)opt.iterations,(int)inverse.evaluations,(int)inverse.gradient_calls,(int)inverse.recomputed,
        inverse.max_true_residual,inverse.forward_seconds,inverse.reverse_seconds));
    gate(opt.reason>0&&E<.01&&P<.01&&held<.005&&opt.objective<initial*1e-4,"noisy sparse FSI action inverse tolerance");
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int status=0;
    try{
        gate(argc>=3,"case and fresh inverse directory required");MPI_Comm comm=PETSC_COMM_WORLD;fs::path root=argv[2];fresh_directory(comm,root);
        auto c=fixture_config(argv[1],root/"unused.vtu");c.time_integration.scheme=TimeScheme::bdf2;
        EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free","true"));
        EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc","true"));
        bool vessel=argc>3&&std::string(argv[3])=="vessel";
        auto mesh=partition(comm,c,root);verify(comm,mesh,c,root,vessel);report_rank_peak_rss(comm);
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';status=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())status=1;return status;
}
