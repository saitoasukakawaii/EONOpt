#include "action_fixture.hpp"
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
void verify(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root,bool compare){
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
    double error=0;auto result=run(comm,mesh,c,root/"base",2,cost,dp,true,true,[&](const FsiStageLinearizationView& v){error=std::max(error,audit_actions(v,reference,false));});
    if(compare)gate(error<2e-10&&std::abs(result.value-reference_value)<1e-9*std::max(1.,std::abs(reference_value)),"local vs assembled history operator/trajectory");
    auto g=gather_parameters(result.gradient.get());double adj=std::inner_product(g.begin(),g.end(),dp.begin(),0.);
    gate(std::abs(adj-result.tangent)<1e-8*std::max(1.,std::abs(adj)),"action tangent/adjoint mismatch");
    auto evaluate=[&](double e,const char* name){
        auto q=c;q.fsi.young+=e*dp[0];q.fsi.solid_density+=e*dp[1];q.fsi.pressure+=e*dp[2];
        if(dp.size()>3){auto& port=q.fsi.domains.rcr_outlets.front();port.proximal_resistance+=e*dp[3];port.distal_resistance+=e*dp[4];port.compliance+=e*dp[5];}
        return run(comm,mesh,q,root/name,2,cost,dp,false).value;
    };
    double eps=1e-4,fd=(evaluate(eps,"plus")-evaluate(-eps,"minus"))/(2*eps);
    double fd_error=std::abs(adj-fd)/std::max(1e-9,std::abs(fd));gate(fd_error<3e-5,"local action full nonlinear gradient FD mismatch");
    int ranks;MPI_Comm_size(comm,&ranks);
    EONSIM_PETSC(PetscPrintf(comm,"FSI_ACTION_AUDIT ranks=%d cells=%lld steps=%d matrix_error=%.17g adjoint=%.17g fd=%.17g gradient_relative=%.17g replay_error=%.17g recomputed=%d peak_live_derivative_steps=1 plan_entries=%llu plan_bytes=%llu forward_seconds=%.17g reverse_seconds=%.17g max_true_residual=%.17g max_tolerance_ratio=%.17g max_ksp_iterations=%d PASS\n",
        ranks,(long long)mesh.global_cells,(int)result.steps,error,adj,fd,fd_error,result.max_replay_error,(int)result.recomputed,
        result.max_plan_entries,result.max_plan_bytes,result.forward_seconds,result.reverse_seconds,(double)result.linear.max_relative_residual,
        (double)result.linear.max_tolerance_ratio,(int)result.linear.max_iterations));
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int rc=0;
    try{
        gate(argc>=4,"case, fresh work directory, mode required");MPI_Comm comm=PETSC_COMM_WORLD;
        fs::path root=argv[2];std::string mode=argv[3];fresh_directory(comm,root);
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
        auto mesh=partition(comm,c,root);verify(comm,mesh,c,root,mode!="scaled");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';rc=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
