#include "eonsim/fsi.hpp"
#include "eonsim/fsi_domains.hpp"
#include "eonopt/petsc_implicit_history.hpp"
#include "eonopt/hpc_backends.hpp"
#include <filesystem>
#include <iostream>
#include <fstream>
#include <sstream>
#include <memory>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

using namespace eonsim;
namespace fs=std::filesystem;
namespace {
using V=PetscOwner<Vec,VecDestroy>;
using M=PetscOwner<Mat,MatDestroy>;
using K=PetscOwner<KSP,KSPDestroy>;
void gate(bool pass,const char* msg){if(!pass)throw std::runtime_error(msg);}
double dot(Vec x,Vec y){PetscScalar d;EONSIM_PETSC(VecDot(x,y,&d));return d;}
double norm(Vec x){PetscReal n;EONSIM_PETSC(VecNorm(x,NORM_2,&n));return n;}
V duplicate(Vec v,bool copy=false){V a;EONSIM_PETSC(VecDuplicate(v,a.put()));if(copy)EONSIM_PETSC(VecCopy(v,a.get()));else EONSIM_PETSC(VecSet(a.get(),0));return a;}
M duplicate(Mat m){M a;EONSIM_PETSC(MatDuplicate(m,MAT_COPY_VALUES,a.put()));return a;}
double relative(Vec x,Vec y){auto d=duplicate(x);EONSIM_PETSC(VecWAXPY(d.get(),-1,y,x));return norm(d.get())/std::max(1e-12,norm(y));}
void fill(Vec v,const std::vector<double>& values){
    PetscInt lo,hi;PetscScalar* x=nullptr;EONSIM_PETSC(VecGetOwnershipRange(v,&lo,&hi));EONSIM_PETSC(VecGetArray(v,&x));
    for(PetscInt i=lo;i<hi;++i)x[i-lo]=values.at(i);EONSIM_PETSC(VecRestoreArray(v,&x));
}
void direction(Vec v,double w){
    PetscInt lo,hi;PetscScalar* x=nullptr;EONSIM_PETSC(VecGetOwnershipRange(v,&lo,&hi));EONSIM_PETSC(VecGetArray(v,&x));
    for(PetscInt i=lo;i<hi;++i)x[i-lo]=std::sin(w*(i+1.));EONSIM_PETSC(VecRestoreArray(v,&x));
}
K solver(Mat a,Mat preconditioner=nullptr){
    K k;MPI_Comm comm=PetscObjectComm((PetscObject)a);EONSIM_PETSC(KSPCreate(comm,k.put()));
    EONSIM_PETSC(KSPSetOperators(k.get(),a,preconditioner?preconditioner:a));
    EONSIM_PETSC(KSPSetType(k.get(),preconditioner?KSPGMRES:KSPPREONLY));PC pc;EONSIM_PETSC(KSPGetPC(k.get(),&pc));
    EONSIM_PETSC(PCSetType(pc,PCLU));EONSIM_PETSC(PCFactorSetMatSolverType(pc,MATSOLVERMUMPS));
    EONSIM_PETSC(KSPSetTolerances(k.get(),1e-12,1e-13,PETSC_DEFAULT,100));
    EONSIM_PETSC(KSPSetErrorIfNotConverged(k.get(),PETSC_TRUE));return k;
}
std::vector<double> physical(const Config& c){
    std::vector<double> p{c.fsi.young,c.fsi.solid_density,c.fsi.pressure};
    for(const auto& o:c.fsi.domains.rcr_outlets)p.insert(p.end(),{o.proximal_resistance,o.distal_resistance,o.compliance});
    return p;
}
Config changed(Config c,const std::vector<double>& p){
    gate(p.size()==physical(c).size(),"parameter dimension");c.fsi.young=p[0];c.fsi.solid_density=p[1];c.fsi.pressure=p[2];
    for(std::size_t i=0;i<c.fsi.domains.rcr_outlets.size();++i){auto& o=c.fsi.domains.rcr_outlets[i];o.proximal_resistance=p[3+3*i];o.distal_resistance=p[4+3*i];o.compliance=p[5+3*i];}
    return c;
}
struct Step{
    int k;
    V q,after,stage_cost,end_cost,param_cost;
    M A,B,P,C,D,Q;
    explicit Step(const FsiStageLinearizationView& v):k(v.step),q(duplicate(v.stage,true)),after(duplicate(v.history->after,true)),
        stage_cost(duplicate(v.stage)),end_cost(duplicate(v.history->after)),A(duplicate(v.tangent)),
        B(duplicate(v.history->residual_history)),P(duplicate(v.history->residual_parameters)),
        C(duplicate(v.history->endpoint_stage)),D(duplicate(v.history->endpoint_history)),Q(duplicate(v.history->endpoint_parameters)){
        EONSIM_PETSC(MatCreateVecs(P.get(),param_cost.put(),nullptr));EONSIM_PETSC(VecSet(param_cost.get(),0));
    }
    eonopt::PetscImplicitTransition ops(KSP solver)const{return {solver,B.get(),P.get(),C.get(),D.get(),Q.get()};}
};
struct Trace{double value=0,action_error=0,tangent=0;V last,initial;std::vector<std::unique_ptr<Step>> steps;};
double cost(const FsiStageLinearizationView& v,Vec jq=nullptr,Vec jh=nullptr){
    // Include BOTH stage and endpoint objective dependence; the endpoint
    // term makes missing wall/mesh/rate history maps observable.
    const double w=.02+.01*v.step,wh=.005;
    if(jq){EONSIM_PETSC(VecCopy(v.stage,jq));EONSIM_PETSC(VecScale(jq,w));}
    if(jh){EONSIM_PETSC(VecCopy(v.history->after,jh));EONSIM_PETSC(VecScale(jh,wh));}
    return .5*w*dot(v.stage,v.stage)+.5*wh*dot(v.history->after,v.history->after);
}
double shell_audit(const FsiStageLinearizationView& v){
    auto d=duplicate(v.stage),a=duplicate(v.stage),b=duplicate(v.stage);direction(d.get(),.21);
    EONSIM_PETSC(MatMult(v.tangent,d.get(),a.get()));EONSIM_PETSC(MatMult(v.state_action,d.get(),b.get()));double e=relative(b.get(),a.get());
    EONSIM_PETSC(MatMultTranspose(v.tangent,d.get(),a.get()));EONSIM_PETSC(MatMultTranspose(v.state_action,d.get(),b.get()));
    e=std::max(e,relative(b.get(),a.get()));gate(e<1e-11,"on-demand state shell transpose mismatch");return e;
}
Trace trace(MPI_Comm comm,const MeshPartition& mesh,const Config& c,const std::vector<double>& dir,bool tape,bool audit){
    Trace t;V old,dp;
    solve_fsi_history_linearized(comm,mesh,c,[&](const FsiStageLinearizationView& v){
        gate(v.history&&v.history->parameter_names.size()==dir.size(),"missing history view");
        if(!t.initial.get()){t.initial=duplicate(v.history->before,true);old=duplicate(v.history->before);
            EONSIM_PETSC(MatCreateVecs(v.history->residual_parameters,dp.put(),nullptr));fill(dp.get(),dir);}
        if(t.last.get())gate(relative(v.history->before,t.last.get())<1e-12,"accepted history continuity");
        t.last=duplicate(v.history->after,true);t.value+=cost(v);
        if(audit){
            t.action_error=std::max(t.action_error,shell_audit(v));
            auto next=duplicate(v.history->after),dq=duplicate(v.stage),jq=duplicate(v.stage),jh=duplicate(v.history->after);
            auto k=solver(v.state_action,v.tangent);
            eonopt::PetscImplicitTransition ops{k.get(),v.history->residual_history,v.history->residual_parameters,
                v.history->endpoint_stage,v.history->endpoint_history,v.history->endpoint_parameters};
            EONSIM_PETSC(eonopt::implicit_transition_tangent(ops,old.get(),dp.get(),dq.get(),next.get()));
            cost(v,jq.get(),jh.get());t.tangent+=dot(jq.get(),dq.get())+dot(jh.get(),next.get());old=std::move(next);
        }
        if(tape){auto step=std::make_unique<Step>(v);cost(v,step->stage_cost.get(),step->end_cost.get());t.steps.push_back(std::move(step));}
    });
    return t;
}
V reverse(const Trace& t){
    gate(!t.steps.empty(),"empty tape");auto carry=duplicate(t.steps.back()->after.get()),g=duplicate(t.steps.back()->param_cost.get());
    for(auto i=t.steps.rbegin();i!=t.steps.rend();++i){auto& s=**i;auto next=duplicate(carry.get());auto k=solver(s.A.get());
        EONSIM_PETSC(eonopt::implicit_transition_reverse(s.ops(k.get()),s.stage_cost.get(),s.end_cost.get(),s.param_cost.get(),carry.get(),next.get(),g.get()));
        carry=std::move(next);}
    return g;
}
std::vector<double> gather(Vec x){
    VecScatter scatter=nullptr;V all;EONSIM_PETSC(VecScatterCreateToAll(x,&scatter,all.put()));
    EONSIM_PETSC(VecScatterBegin(scatter,x,all.get(),INSERT_VALUES,SCATTER_FORWARD));EONSIM_PETSC(VecScatterEnd(scatter,x,all.get(),INSERT_VALUES,SCATTER_FORWARD));
    PetscInt n;const PetscScalar* a;EONSIM_PETSC(VecGetSize(all.get(),&n));EONSIM_PETSC(VecGetArrayRead(all.get(),&a));std::vector<double> out(a,a+n);
    EONSIM_PETSC(VecRestoreArrayRead(all.get(),&a));EONSIM_PETSC(VecScatterDestroy(&scatter));return out;
}
double inner(const std::vector<double>& x,const std::vector<double>& y){return std::inner_product(x.begin(),x.end(),y.begin(),0.);}
fs::path generation(const fs::path& directory,int step){
    fs::path found;
    for(const auto& e:fs::directory_iterator(directory))if(e.is_directory()&&fs::exists(e.path()/"manifest")){
        std::ifstream in(e.path()/"manifest");std::string format;int ranks=0,k=-1;in>>format>>ranks>>k;
        if(in&&format=="EONSim_checkpoint_v3"&&k==step){gate(found.empty(),"duplicate native checkpoint generation");found=e.path();}}
    gate(!found.empty(),"native checkpoint generation missing");return found;
}
// Retain only one reconstructed segment (<= interval steps); the forward
// native checkpoint is the complete solver history, not just q.
V replay(MPI_Comm comm,const MeshPartition& mesh,Config c,const Trace& reference,int interval){
    auto g=duplicate(reference.steps.back()->param_cost.get()),carry=duplicate(reference.last.get());
    int recomputed=0,peak=0;
    for(int end=static_cast<int>(reference.steps.size());end>0;){
        const int begin=((end-1)/interval)*interval;auto variant=c;variant.checkpoint.clear();variant.stop_after=end;
        variant.restart=begin?generation(c.checkpoint,begin):fs::path{};
        std::vector<std::unique_ptr<Step>> segment;
        solve_fsi_history_linearized(comm,mesh,variant,[&](const FsiStageLinearizationView& v){
            gate(v.step>begin&&v.step<=end,"unexpected replay time level");
            const auto& ref=*reference.steps.at(v.step-1);
            gate(relative(v.stage,ref.q.get())<1e-8&&relative(v.history->after,ref.after.get())<1e-8,"native checkpoint replay differs");
            auto s=std::make_unique<Step>(v);cost(v,s->stage_cost.get(),s->end_cost.get());segment.push_back(std::move(s));++recomputed;
        });
        gate(segment.size()==static_cast<std::size_t>(end-begin),"incomplete replay segment");peak=std::max(peak,static_cast<int>(segment.size()));
        for(auto i=segment.rbegin();i!=segment.rend();++i){auto& s=**i;auto next=duplicate(carry.get());auto k=solver(s.A.get());
            EONSIM_PETSC(eonopt::implicit_transition_reverse(s.ops(k.get()),s.stage_cost.get(),s.end_cost.get(),s.param_cost.get(),carry.get(),next.get(),g.get()));carry=std::move(next);}
        end=begin;
    }
    gate(peak<=interval&&recomputed==static_cast<int>(reference.steps.size()),"checkpoint segment accounting");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_NATIVE_REPLAY recomputed=%d peak_segment=%d\n",recomputed,peak));return g;
}
void verify(MPI_Comm comm,const MeshPartition& mesh,Config c,const std::string& name,const fs::path& work,bool checkpoint){
    auto p=physical(c),dir=p;for(std::size_t i=0;i<p.size();++i)dir[i]=(.07+.02*i)*p[i]*(i%2?-1:1);
    if(checkpoint){c.checkpoint=work/"native";c.fsi.checkpoint_interval=2;}
    auto base=trace(comm,mesh,c,dir,true,true);gate(base.steps.size()>=3,"expected at least three accepted steps");
    auto grad=reverse(base);auto gv=gather(grad.get());double adj=inner(gv,dir);
    gate(std::abs(adj-base.tangent)<1e-8*std::max(1.,std::abs(adj)),"multi-step tangent/adjoint disagree");
    auto cost_at=[&](const std::vector<double>& p2){
        auto q=changed(c,p2);q.checkpoint.clear();return trace(comm,mesh,q,dir,false,false).value;};
    const double eps=1e-4;auto plus=p,minus=p;for(std::size_t i=0;i<p.size();++i){plus[i]+=eps*dir[i];minus[i]-=eps*dir[i];}
    double fd=(cost_at(plus)-cost_at(minus))/(2*eps),error=std::abs(fd-adj)/std::max(1e-9,std::abs(fd));
    EONSIM_PETSC(PetscPrintf(comm,"FSI_HISTORY %s steps=%d objective=%.17g tangent=%.17g adjoint=%.17g fd=%.17g relative=%.17g shell=%.17g\n",
        name.c_str(),static_cast<int>(base.steps.size()),base.value,base.tangent,adj,fd,error,base.action_error));
    gate(error<3e-5,"full nonlinear multistep objective gradient FD");
    // Per-parameter independent full solves avoid cancellation in one
    // aggregate direction, especially for RCR parameters with different units.
    double worst=0;
    for(std::size_t j=0;j<p.size();++j){plus=p;minus=p;double h=1e-4*std::max(std::abs(p[j]),1e-3);plus[j]+=h;minus[j]-=h;
        double df=(cost_at(plus)-cost_at(minus))/(2*h);
        double e=std::abs(df-gv[j])/std::max(1e-7,std::abs(df));worst=std::max(worst,e);
        EONSIM_PETSC(PetscPrintf(comm,"FSI_PARAMETER %s index=%d gradient=%.17g fd=%.17g relative=%.17g\n",name.c_str(),static_cast<int>(j),gv[j],df,e));}
    gate(worst<8e-5,"individual multistep FSI parameter gradients");
    if(checkpoint){auto g=replay(comm,mesh,c,base,2);double e=relative(g.get(),grad.get());
        EONSIM_PETSC(PetscPrintf(comm,"FSI_REPLAY_GRADIENT %s relative=%.17g\n",name.c_str(),e));gate(e<1e-8,"native replay adjoint mismatch");}
}
// Synthetic field calibration, using actual nonlinear solves and the exact
// reverse history gradient in TAO. No FD is used for optimizer gradients.
struct Inverse {
    MPI_Comm comm;
    const MeshPartition& mesh;
    Config config;
    std::vector<V> target;
    V weight;
    std::array<double,2> lower{80.,.65},upper{160.,1.25};
    int evaluations=0;
    std::array<double,2> physical_at(const std::vector<double>& z)const{
        gate(z.size()==2,"inverse dimension");return {lower[0]+(upper[0]-lower[0])*z[0],lower[1]+(upper[1]-lower[1])*z[1]};
    }
    void observations(){
        solve_fsi_history_linearized(comm,mesh,config,[&](const FsiStageLinearizationView& v){
            target.push_back(duplicate(v.history->after,true));});
        gate(target.size()==4,"inverse target steps");weight=duplicate(target.front().get());
        PetscInt lo,hi;PetscScalar* w;EONSIM_PETSC(VecGetOwnershipRange(weight.get(),&lo,&hi));EONSIM_PETSC(VecGetArray(weight.get(),&w));
        for(PetscInt i=lo;i<hi;++i){
            int c=i%38;double scale=0;
            if(c<3||(c>=7&&c<10))scale=.02;
            else if(c==3)scale=1.;
            else if(c>=4&&c<13)scale=.001;
            w[i-lo]=scale>0?1./(4*mesh.global_nodes*scale*scale):0.;
        }
        EONSIM_PETSC(VecRestoreArray(weight.get(),&w));
    }
    double evaluate(const std::vector<double>& z,Vec gradient){
        auto p=physical_at(z);auto c=config;c.fsi.young=p[0];c.fsi.pressure=p[1];Trace tape;
        solve_fsi_history_linearized(comm,mesh,c,[&](const FsiStageLinearizationView& v){
            auto s=std::make_unique<Step>(v);auto residual=duplicate(v.history->after);
            EONSIM_PETSC(VecWAXPY(residual.get(),-1.,target.at(v.step-1).get(),v.history->after));
            EONSIM_PETSC(VecPointwiseMult(s->end_cost.get(),residual.get(),weight.get()));
            tape.value+=.5*dot(residual.get(),s->end_cost.get());tape.steps.push_back(std::move(s));
        });
        gate(tape.steps.size()==target.size(),"inverse step schedule changed");
        if(gradient){
            auto g=reverse(tape);auto raw=gather(g.get());
            fill(gradient,{raw[0]*(upper[0]-lower[0]),raw[2]*(upper[1]-lower[1])});
        }
        ++evaluations;return tape.value;
    }
    static PetscErrorCode callback(Tao,Vec x,PetscReal* f,Vec g,void* ctx){
        PetscFunctionBeginUser;auto& q=*static_cast<Inverse*>(ctx);
        try{*f=q.evaluate(gather(x),g);}catch(const std::exception& e){SETERRQ(q.comm,PETSC_ERR_LIB,"%s",e.what());}
        catch(...){SETERRQ(q.comm,PETSC_ERR_LIB,"FSI inverse failed");}
        PetscFunctionReturn(0);
    }
};
void optimize(MPI_Comm comm,const MeshPartition& mesh,Config c){
    Inverse q{comm,mesh,c};q.observations();
    V x,lo,hi,g;EONSIM_PETSC(VecCreateMPI(comm,PETSC_DECIDE,2,x.put()));
    lo=duplicate(x.get());hi=duplicate(x.get());g=duplicate(x.get());EONSIM_PETSC(VecSet(hi.get(),1.));
    std::vector<double> start{(95.-80.)/80.,(1.13-.65)/.60};fill(x.get(),start);
    double initial=q.evaluate(start,g.get());auto zgrad=gather(g.get());
    // Before optimization, independently verify the normalized-coordinate gradient.
    for(int i=0;i<2;++i){auto a=start,b=start;a[i]+=1e-5;b[i]-=1e-5;
        double fd=(q.evaluate(a,nullptr)-q.evaluate(b,nullptr))/2e-5;
        gate(std::abs(fd-zgrad[i])<3e-6*std::max(1.,std::abs(fd)),"inverse normalized gradient FD");}
    auto result=eonopt::optimize_tao(x.get(),lo.get(),hi.get(),Inverse::callback,&q,100,60);
    auto recovered=q.physical_at(gather(x.get()));
    double e=std::abs(recovered[0]-c.fsi.young)/c.fsi.young,p=std::abs(recovered[1]-c.fsi.pressure)/c.fsi.pressure;
    EONSIM_PETSC(PetscPrintf(comm,"FSI_ADJOINT_INVERSE true_E=%.17g E=%.17g true_P=%.17g P=%.17g E_error=%.17g P_error=%.17g J_initial=%.17g J_final=%.17g reason=%d iterations=%d total_evaluations=%d\n",
        c.fsi.young,recovered[0],c.fsi.pressure,recovered[1],e,p,initial,(double)result.objective,(int)result.reason,(int)result.iterations,q.evaluations));
    gate(result.reason>0&&e<.005&&p<.005&&result.objective<initial*1e-5,"actual adjoint multi-parameter inverse failed");
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int status=0;
    try{
        gate(argc>=4,"case path, work directory and scheme required");MPI_Comm comm=PETSC_COMM_WORLD;int rank,size;MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&size);
        fs::path work=argv[2];std::string name=argv[3];auto c=read_config(argv[1]);
        c.fsi.steps=4;c.fsi.dt=.017;c.fsi.young=121.3;c.fsi.solid_density=1.07;c.fsi.pressure=.91;c.fsi.pressure_time.reset();
        c.fsi.output_interval=0;c.output=work/"unused.vtu";c.time_control.max_retries=0;
        c.solver.relative_tolerance=1e-11;c.solver.absolute_tolerance=1e-12;
        if(name=="bdf2"){c.time_integration.scheme=TimeScheme::bdf2;c.time_control.step_sizes={.015,.018,.016,.019};}
        else if(name=="alpha"||name=="rcr"||name=="svfsi"){c.time_integration.scheme=TimeScheme::generalized_alpha;c.time_integration.rho_infinity=.5;
            c.time_control.step_sizes={.015,.018,.016,.019};c.fsi.mesh_elasticity_poisson=.3;c.fsi.regular_tet_stabilization=true;c.fsi.stabilization_tau.reset();}
        else c.time_integration.scheme=TimeScheme::backward_euler;
        if(name=="svfsi"){c.fsi.svfsi_time_integration=true;c.fsi.solid_law=SolidLaw::nhk_m94;}
        if(name=="rcr"||name=="rcr-bdf2"){
            if(name=="rcr-bdf2"){c.time_integration.scheme=TimeScheme::bdf2;c.time_control.step_sizes={.015,.018,.016,.019};}
            auto& d=c.fsi.domains;d.pressure_tags.push_back(4);
            auto& bc=d.fluid_constraints;
            bc.erase(std::remove_if(bc.begin(),bc.end(),[](const auto& v){return v.tag==4;}),bc.end());
            // A stationary RCR face must have all ALE components fixed and
            // no fluid-solid trace nodes. x-min (tag 1) satisfies this;
            // y-max (tag 4) intersects the moving interface and is used
            // only for the moving-plane alpha variant.
            RcrOutlet port{};port.tag=name=="rcr-bdf2"?1:4;port.proximal_resistance=1.4;port.distal_resistance=3.2;port.compliance=.2;
            port.distal_pressure=.05;port.initial_capacitor_pressure=.08;
            if(name=="rcr")port.moving_plane_axis=1;
            d.rcr_outlets.push_back(port);
        }
        if(rank==0)fs::create_directories(work);MPI_Barrier(comm);
        MeshPartition mesh;
        if(size==1)mesh=read_fsi_domains(c.mesh,c.fsi.domains);
        else{if(rank==0){auto global=read_fsi_domains(c.mesh,c.fsi.domains);prepare_partitions(global,size,work/"partition");}
            MPI_Barrier(comm);mesh=read_partition(work/"partition",rank,size);}
        if(name=="inverse")optimize(comm,mesh,c);
        else verify(comm,mesh,c,name,work,name=="bdf2"||name=="alpha"||name=="rcr"||name=="rcr-bdf2");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';status=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())status=1;return status;
}
