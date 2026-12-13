#include "action_fixture.hpp"
#include <eonopt/hpc_backends.hpp>
using namespace action_fixture;
namespace {
constexpr double lo=75.,span=100.;
const std::vector<std::string> names{"young","solid_density","pressure","young_group_0","young_group_1"};
void basis(Config& c,const MeshPartition& global){
    double xmin=std::numeric_limits<double>::infinity(),xmax=-xmin;
    auto center=[&](const Tet4& cell){double x=0;for(auto n:cell.nodes)x+=global.nodes[n].position[0]/4.;return x;};
    for(const auto& cell:global.cells)if(cell.physical_tag==c.fsi.domains.solid_region){
        auto x=center(cell);xmin=std::min(xmin,x);xmax=std::max(xmax,x);
    }
    gate(xmax>xmin,"material basis requires nonzero axial extent");
    c.fsi.young_groups={{101.7,{}},{148.2,{}}};std::size_t fallback=0;
    for(const auto& cell:global.cells)if(cell.physical_tag==c.fsi.domains.solid_region){
        double t=(center(cell)-xmin)/(xmax-xmin);
        if(t<.35)c.fsi.young_groups[0].cells.push_back(cell.global_id);
        else if(t>.65)c.fsi.young_groups[1].cells.push_back(cell.global_id);
        else ++fallback;
    }
    for(auto& g:c.fsi.young_groups){std::sort(g.cells.begin(),g.cells.end());gate(!g.cells.empty(),"empty material group");}
    gate(fallback>0,"fallback material must remain observable");
}
std::vector<double> physical(const Config& c){return {c.fsi.young,c.fsi.solid_density,c.fsi.pressure,c.fsi.young_groups[0].value,c.fsi.young_groups[1].value};}
Config set(Config c,const std::vector<double>& p){
    gate(p.size()==5,"material parameter dimension");c.fsi.young=p[0];c.fsi.solid_density=p[1];c.fsi.pressure=p[2];
    for(int i=0;i<2;++i)c.fsi.young_groups[i].value=p[i+3];return c;
}
void compare_columns(const FsiStageLinearizationView& v,const fs::path& root,bool reference){
    const auto& h=*v.history;gate(h.parameter_names==names,"stable Young group parameter order");
    auto m=h.residual_parameters;V p,x;EONSIM_PETSC(MatCreateVecs(m,p.put(),x.put()));
    auto y=duplicate(x.get()),t=duplicate(p.get());direction(x.get(),.31);
    for(int j=0;j<5;++j){
        std::vector<double> e(5);e[j]=1.;fill(p.get(),e);
        EONSIM_PETSC(MatMult(m,p.get(),y.get()));gate(norm(y.get())>1e-10,"unobservable material column");
        EONSIM_PETSC(MatMultTranspose(m,x.get(),t.get()));
        gate(std::abs(dot(y.get(),x.get())-dot(p.get(),t.get()))<1e-12*std::max(1.,norm(y.get())*norm(x.get())),"material transpose identity");
        auto path=root/("column-"+std::to_string(v.step)+"-"+std::to_string(j)+".vec");
        if(reference)save(y.get(),path);else {auto z=read(y.get(),path);gate(relative(y.get(),z.get())<1e-10,"material action/assembled column differs");}
    }
}
struct Fit{
    MPI_Comm comm;const MeshPartition& mesh;Config truth;fs::path root;
    V weight;int evaluations=0,gradient_evaluations=0;
    void observations(){
        auto path=root/"observations";fresh_directory(comm,path);
        solve_fsi_history_recomputed_actions(comm,mesh,truth,[&](const FsiStageLinearizationView& v){
            if(!weight.get()){
                weight=duplicate(v.stage);PetscScalar* w;EONSIM_PETSC(VecGetArray(weight.get(),&w));
                for(PetscInt i=0;i<v.layout.owned;++i){
                    const auto& key=v.layout.owned_semantics[i];
                    // Use all physical solid velocity measurements and pressure;
                    // nondimensionalize by fixed, declared measurement scales.
                    bool solid=key.domain==DofDomain::solid&&key.quantity==DofQuantity::velocity;
                    bool pressure=key.domain==DofDomain::fluid&&key.quantity==DofQuantity::pressure;
                    double scale=solid?.02:1.;
                    w[i]=(solid||pressure)?1./(scale*scale*v.layout.global*truth.fsi.steps):0.;
                }
                EONSIM_PETSC(VecRestoreArray(weight.get(),&w));
            }
            save(v.stage,path/("q-"+std::to_string(v.step)+".vec"));
        });
    }
    double evaluate(const std::vector<double>& z,Vec gradient){
        auto c=truth;c.fsi.young_groups[0].value=lo+span*z[0];c.fsi.young_groups[1].value=lo+span*z[1];
        auto cost=[&](const FsiStageLinearizationView& v,Vec jq,Vec jh){
            auto target=read(v.stage,root/"observations"/("q-"+std::to_string(v.step)+".vec"));
            auto r=duplicate(v.stage),w=duplicate(v.stage);
            EONSIM_PETSC(VecWAXPY(r.get(),-1.,target.get(),v.stage));EONSIM_PETSC(VecPointwiseMult(w.get(),weight.get(),r.get()));
            if(jq)EONSIM_PETSC(VecCopy(w.get(),jq));if(jh)EONSIM_PETSC(VecSet(jh,0));
            return .5*dot(r.get(),w.get());
        };
        auto a=run(comm,mesh,c,root/("eval-"+std::to_string(++evaluations)),2,cost,{0,0,0,0,0},gradient!=nullptr,false,{},true);
        if(gradient){auto g=gather_parameters(a.gradient.get());fill(gradient,{span*g[3],span*g[4]});++gradient_evaluations;}
        return a.value;
    }
    static PetscErrorCode callback(Tao,Vec x,PetscReal* f,Vec g,void* raw){
        PetscFunctionBeginUser;auto& a=*static_cast<Fit*>(raw);
        try{*f=a.evaluate(gather_parameters(x),g);}catch(const std::exception& e){SETERRQ(a.comm,PETSC_ERR_LIB,"%s",e.what());}
        catch(...){SETERRQ(a.comm,PETSC_ERR_LIB,"Young group inverse failed");}
        PetscFunctionReturn(0);
    }
};
void audit(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root){
    auto cost=[](const FsiStageLinearizationView& v,Vec jq,Vec jh){
        if(jq){EONSIM_PETSC(VecCopy(v.stage,jq));EONSIM_PETSC(VecScale(jq,.02));}
        if(jh){EONSIM_PETSC(VecCopy(v.history->after,jh));EONSIM_PETSC(VecScale(jh,.001));}
        return .01*dot(v.stage,v.stage)+.0005*dot(v.history->after,v.history->after);
    };
    auto ref=root/"reference";fresh_directory(comm,ref);
    double value=0;
    // Actual assembled primal and assembled derivative reference.
    EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free","false"));
    EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc","false"));
    solve_fsi_history_linearized(comm,mesh,c,[&](const FsiStageLinearizationView& v){compare_columns(v,ref,true);value+=cost(v,nullptr,nullptr);});
    EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free","true"));
    EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc","true"));
    std::vector<double> direction{4.,.12,.07,-5.,8.};
    auto result=run(comm,mesh,c,root/"gradient",2,cost,direction,true,true,[&](const FsiStageLinearizationView& v){compare_columns(v,ref,false);},true);
    gate(std::abs(result.value-value)<1e-9*std::max(1.,std::abs(value)),"heterogeneous assembled/action primal difference");
    auto g=gather_parameters(result.gradient.get());double max_fd=0;
    auto p=physical(c);
    for(int j=0;j<5;++j){
        auto a=p,b=p;double eps=1e-4*std::max(1e-3,std::abs(p[j]));a[j]+=eps;b[j]-=eps;
        double f=(run(comm,mesh,set(c,a),root/("plus-"+std::to_string(j)),2,cost,direction,false,false,{},true).value-
            run(comm,mesh,set(c,b),root/("minus-"+std::to_string(j)),2,cost,direction,false,false,{},true).value)/(2*eps);
        double error=std::abs(g[j]-f)/std::max(1e-8,std::abs(f));max_fd=std::max(error,max_fd);
        EONSIM_PETSC(PetscPrintf(comm,"FSI_YOUNG_GROUP_GRADIENT index=%d exact=%.17g fd=%.17g relative=%.17g\n",j,g[j],f,error));
    }
    gate(max_fd<5e-5&&std::abs(std::inner_product(g.begin(),g.end(),direction.begin(),0.)-result.tangent)<1e-8,"heterogeneous total gradient");
    auto invalid=c;invalid.fsi.young_groups[0].value+=1.;invalid.restart=generation(root/"gradient"/"native",2);invalid.stop_after=3;
    bool rejected=false;try{solve_fsi_history_recomputed_actions(comm,mesh,invalid,[](const FsiStageLinearizationView&){throw std::logic_error("unexpected callback");});}
    catch(const std::runtime_error& e){rejected=std::string(e.what()).find("signature")!=std::string::npos;}
    // Native restart must reject a material change before consuming a stage.
    gate(rejected,"material-sensitive restart signature not rejected");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_YOUNG_GROUP_AUDIT cells=%lld group0=%d group1=%d gradient_relative=%.17g replay_error=%.17g PASS\n",
        (long long)mesh.global_cells,(int)c.fsi.young_groups[0].cells.size(),(int)c.fsi.young_groups[1].cells.size(),max_fd,result.max_replay_error));
}
void optimize(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root){
    Fit f{comm,mesh,c,root};f.observations();
    V x;EONSIM_PETSC(VecCreateMPI(comm,PETSC_DECIDE,2,x.put()));auto lower=duplicate(x.get()),upper=duplicate(x.get()),g=duplicate(x.get());
    EONSIM_PETSC(VecSet(upper.get(),1.));fill(x.get(),{.48,.42});
    double initial=f.evaluate(gather_parameters(x.get()),g.get());
    auto result=eonopt::optimize_tao(x.get(),lower.get(),upper.get(),Fit::callback,&f,100,60);auto z=gather_parameters(x.get());
    double E0=lo+span*z[0],E1=lo+span*z[1],err0=std::abs(E0-c.fsi.young_groups[0].value)/c.fsi.young_groups[0].value,
           err1=std::abs(E1-c.fsi.young_groups[1].value)/c.fsi.young_groups[1].value;
    EONSIM_PETSC(PetscPrintf(comm,"FSI_YOUNG_GROUP_INVERSE E0=%.17g E1=%.17g error0=%.17g error1=%.17g J0=%.17g J=%.17g iterations=%d evaluations=%d reason=%d\n",
        E0,E1,err0,err1,initial,(double)result.objective,(int)result.iterations,f.evaluations,(int)result.reason));
    gate(result.reason>0&&std::max(err0,err1)<.01&&result.objective<initial*1e-4,"heterogeneous material group inverse failed");
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int status=0;
    try{
        gate(argc>=4,"case, new work directory, scheme required");auto comm=PETSC_COMM_WORLD;fs::path root=argv[2];fresh_directory(comm,root);
        auto c=fixture_config(argv[1],root/"unused.vtu");c.fsi.steps=4;c.fsi.young=126.3;c.fsi.solid_law=SolidLaw::neo_hookean;
        bool alpha=std::string(argv[3])=="alpha";c.time_integration.scheme=alpha?TimeScheme::generalized_alpha:TimeScheme::bdf2;c.time_integration.rho_infinity=.5;
        // The small fixture uses the complete joined mesh ONLY to build stable
        // group metadata, identical for all ranks. Production field input needs
        // a partition-native distributed material mapping.
        auto global=read_fsi_domains(c.mesh,c.fsi.domains);basis(c,global);auto mesh=partition(comm,c,root);
        audit(comm,mesh,c,root);
        if(!alpha)optimize(comm,mesh,c,root);
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';status=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())status=1;return status;
}
