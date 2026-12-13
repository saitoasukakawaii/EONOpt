#include "action_fixture.hpp"
#include <eonopt/petsc_lower_block_pc.hpp>
using namespace action_fixture;
namespace {
std::array<Mat,6> operators(const FsiStageLinearizationView& v,bool reference){
    const auto& h=*v.history;return {reference?v.tangent:v.state_action,h.residual_history,h.residual_parameters,h.endpoint_stage,h.endpoint_history,h.endpoint_parameters};
}
double audit_actions(const FsiStageLinearizationView& v,const fs::path& root,bool reference){
    double maximum=0;int index=0;
    for(Mat m:operators(v,reference)){
        V x,y,mx,mty;EONSIM_PETSC(MatCreateVecs(m,x.put(),y.put()));mx=duplicate(y.get());mty=duplicate(x.get());
        direction(x.get(),.071+index*.019);direction(y.get(),.103+index*.023);
        EONSIM_PETSC(MatMult(m,x.get(),mx.get()));EONSIM_PETSC(MatMultTranspose(m,y.get(),mty.get()));
        double left=dot(y.get(),mx.get()),right=dot(x.get(),mty.get());
        double e=std::abs(left-right)/std::max({1e-12,norm(y.get())*norm(mx.get()),norm(x.get())*norm(mty.get())});
        gate(e<1e-12,"local history transpose dot identity");
        auto file=root/(std::to_string(v.step)+"-"+std::to_string(index));
        if(reference){save(mx.get(),file.string()+"-f.vec");save(mty.get(),file.string()+"-t.vec");}
        else if(!root.empty()){
            auto f=read(mx.get(),file.string()+"-f.vec"),t=read(mty.get(),file.string()+"-t.vec");
            maximum=std::max({maximum,relative(mx.get(),f.get()),relative(mty.get(),t.get())});
        }
        ++index;
    }return maximum;
}
void audit_block_pc(const FsiStageLinearizationView& v,bool schur=false){
    // Structure first, combined fluid velocity/pressure (including port
    // rows) next, mesh last. Only lower blocks retained. In particular the
    // transpose reverses this order and uses each transposed lower block.
    auto fluid=v.layout.fields.at("velocity");const auto& pressure=v.layout.fields.at("pressure");
    fluid.insert(fluid.end(),pressure.begin(),pressure.end());std::sort(fluid.begin(),fluid.end());
    std::vector<std::vector<PetscInt>> groups{v.layout.fields.at("structure"),fluid,v.layout.fields.at("mesh")};
    if(schur)groups={v.layout.fields.at("structure"),v.layout.fields.at("velocity"),pressure,v.layout.fields.at("mesh")};
    for(auto& g:groups)std::sort(g.begin(),g.end());
    // Pressure Schur diagonal surrogate. This is not the exact fluid inverse.
    std::vector<eonopt::BlockSchurCorrection> corrections;
    if(schur)corrections.push_back({2,1});
    eonopt::PetscLowerBlockPC block;EONSIM_PETSC(block.initialize(v.state_preconditioner,groups,MATSOLVERMUMPS,corrections));
    MPI_Comm comm=PetscObjectComm((PetscObject)v.stage);K k;
    EONSIM_PETSC(KSPCreate(comm,k.put()));EONSIM_PETSC(KSPSetOperators(k.get(),v.state_action,v.state_preconditioner));
    EONSIM_PETSC(KSPSetType(k.get(),KSPGMRES));EONSIM_PETSC(KSPSetPCSide(k.get(),PC_RIGHT));EONSIM_PETSC(KSPSetNormType(k.get(),KSP_NORM_UNPRECONDITIONED));
    EONSIM_PETSC(KSPGMRESSetRestart(k.get(),80));EONSIM_PETSC(KSPSetTolerances(k.get(),1e-10,1e-12,PETSC_DEFAULT,500));
    EONSIM_PETSC(KSPSetErrorIfNotConverged(k.get(),PETSC_TRUE));
    PC pc=nullptr;EONSIM_PETSC(KSPGetPC(k.get(),&pc));EONSIM_PETSC(block.attach(pc));EONSIM_PETSC(KSPSetUp(k.get()));
    auto x=duplicate(v.stage),y=duplicate(v.stage),a=duplicate(v.stage),b=duplicate(v.stage),rhs=duplicate(v.stage),solution=duplicate(v.stage);
    direction(x.get(),.19);direction(y.get(),.27);
    EONSIM_PETSC(PCApply(pc,x.get(),a.get()));EONSIM_PETSC(PCApplyTranspose(pc,y.get(),b.get()));
    double e=std::abs(dot(y.get(),a.get())-dot(x.get(),b.get()))/std::max({1e-12,norm(y.get())*norm(a.get()),norm(x.get())*norm(b.get())});
    gate(e<1e-12,"lower block PC transpose dot identity");
    eonopt::PetscTransitionSolveAudit stats;
    EONSIM_PETSC(MatMult(v.state_action,x.get(),rhs.get()));EONSIM_PETSC(eonopt::implicit_detail::solve(k.get(),rhs.get(),solution.get(),false,&stats));
    double forward=relative(solution.get(),x.get());
    EONSIM_PETSC(MatMultTranspose(v.state_action,y.get(),rhs.get()));EONSIM_PETSC(eonopt::implicit_detail::solve(k.get(),rhs.get(),solution.get(),true,&stats));
    double transpose=relative(solution.get(),y.get());
    gate(forward<2e-5&&transpose<2e-5,"block PC manufactured solution mismatch");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_LOWER_BLOCK_PC schur=%d transpose_dot=%.17g forward_error=%.17g transpose_error=%.17g max_true_residual=%.17g max_ksp_iterations=%d PASS\n",
        (int)schur,e,forward,transpose,(double)stats.max_relative_residual,(int)stats.max_iterations));
}
void verify(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root,bool compare,bool regenerate){
    auto cost=[](const FsiStageLinearizationView& v,Vec jq,Vec jh){
        double q=.02+.003*v.step,h=.002;
        if(jq){EONSIM_PETSC(VecCopy(v.stage,jq));EONSIM_PETSC(VecScale(jq,q));}
        if(jh){EONSIM_PETSC(VecCopy(v.history->after,jh));EONSIM_PETSC(VecScale(jh,h));}
        return .5*q*dot(v.stage,v.stage)+.5*h*dot(v.history->after,v.history->after);
    };
    fs::path reference;double reference_value=0;
    if(compare){
        reference=root/"reference";fresh_directory(comm,reference);
        solve_fsi_history_linearized(comm,mesh,c,[&](const FsiStageLinearizationView& v){audit_actions(v,reference,true);reference_value+=cost(v,nullptr,nullptr);});
    }
    std::vector<double> dp{8.,-.13,.07};if(!c.fsi.domains.rcr_outlets.empty())dp.insert(dp.end(),{.15,-.2,.03});
    double error=0;auto result=run(comm,mesh,c,root/"base",2,cost,dp,true,true,[&](const FsiStageLinearizationView& v){error=std::max(error,audit_actions(v,reference,false));if(compare&&v.step==1){audit_block_pc(v);if(regenerate)audit_block_pc(v,true);}},regenerate);
    if(compare)gate(error<2e-10&&std::abs(result.value-reference_value)<1e-9*std::max(1.,std::abs(reference_value)),"local vs assembled history operator/trajectory");
    if(regenerate)gate(result.max_plan_entries==0,"regenerated history retained numerical entries");
    auto g=gather_parameters(result.gradient.get());double adj=std::inner_product(g.begin(),g.end(),dp.begin(),0.);
    gate(std::abs(adj-result.tangent)<1e-8*std::max(1.,std::abs(adj)),"action tangent/adjoint mismatch");
    auto evaluate=[&](double e,const char* name){
        auto q=c;q.fsi.young+=e*dp[0];q.fsi.solid_density+=e*dp[1];q.fsi.pressure+=e*dp[2];
        if(dp.size()>3){auto& port=q.fsi.domains.rcr_outlets.front();port.proximal_resistance+=e*dp[3];port.distal_resistance+=e*dp[4];port.compliance+=e*dp[5];}
        return run(comm,mesh,q,root/name,2,cost,dp,false,false,{},regenerate).value;
    };
    double eps=1e-4,fd=(evaluate(eps,"plus")-evaluate(-eps,"minus"))/(2*eps);
    double fd_error=std::abs(adj-fd)/std::max(1e-9,std::abs(fd));gate(fd_error<3e-5,"local action full nonlinear gradient FD mismatch");
    int ranks;MPI_Comm_size(comm,&ranks);
    EONSIM_PETSC(PetscPrintf(comm,"FSI_ACTION_AUDIT regenerated=%d ranks=%d cells=%lld steps=%d matrix_error=%.17g adjoint=%.17g fd=%.17g gradient_relative=%.17g replay_error=%.17g recomputed=%d peak_live_derivative_steps=1 plan_entries=%llu plan_bytes=%llu forward_seconds=%.17g reverse_seconds=%.17g max_true_residual=%.17g max_tolerance_ratio=%.17g max_ksp_iterations=%d PASS\n",
        (int)regenerate,ranks,(long long)mesh.global_cells,(int)result.steps,error,adj,fd,fd_error,result.max_replay_error,(int)result.recomputed,
        result.max_plan_entries,result.max_plan_bytes,result.forward_seconds,result.reverse_seconds,(double)result.linear.max_relative_residual,
        (double)result.linear.max_tolerance_ratio,(int)result.linear.max_iterations));
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int rc=0;
    try{
        gate(argc>=4,"case, fresh work directory, mode required");MPI_Comm comm=PETSC_COMM_WORLD;
        fs::path root=argv[2];std::string mode=argv[3];bool regenerate=argc>4&&std::string(argv[4])=="regenerate";fresh_directory(comm,root);
        auto c=fixture_config(argv[1],root/"unused.vtu");
        if(mode=="nonmatching")c.time_integration.scheme=TimeScheme::backward_euler;
        else{
            c.time_integration.scheme=mode=="scaled"?TimeScheme::bdf2:TimeScheme::generalized_alpha;
            c.time_integration.rho_infinity=.5;c.fsi.mesh_elasticity_poisson=.3;c.fsi.regular_tet_stabilization=true;c.fsi.stabilization_tau.reset();
            if(mode=="circuit"){
                auto& d=c.fsi.domains;d.pressure_tags.push_back(4);d.fluid_constraints.erase(std::remove_if(d.fluid_constraints.begin(),d.fluid_constraints.end(),[](const auto& bc){return bc.tag==4;}),d.fluid_constraints.end());
                RcrOutlet port{};port.tag=4;port.proximal_resistance=1.6;port.distal_resistance=3.6;port.compliance=.22;port.distal_pressure=.04;port.initial_capacitor_pressure=.07;port.moving_plane_axis=1;d.rcr_outlets.push_back(port);
            }
        }
        // Exercise native forward matrix-free/reduced-PC and the independent
        // adjoint shell/P. Reference observer still assembles exact derivatives
        // only in the separate audit path.
        EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free","true"));
        EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc","true"));
        auto mesh=partition(comm,c,root);verify(comm,mesh,c,root,mode!="scaled",regenerate);report_rank_peak_rss(comm);
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';rc=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
