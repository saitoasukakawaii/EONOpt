#include "action_fixture.hpp"
#include "owned_material_bridge.hpp"
#include <limits>

using namespace action_fixture;
namespace {
// Every control is an independent absolute Young coefficient. The local
// Vec ordering follows the local owned solid-cell order, never global IDs
// converted to floating point or gathered into a replicated parameter vector.
struct Field {
    MPI_Comm comm;std::vector<std::int64_t> ids;V p,d,w;
    Field(MPI_Comm c,const MeshPartition& mesh,const Config& config):comm(c){
        for(const auto& cell:mesh.cells)if(cell.physical_tag==config.fsi.domains.solid_region)ids.push_back(cell.global_id);
        gate(ids.size()<=static_cast<std::size_t>(std::numeric_limits<PetscInt>::max()),"local material count overflow");
        EONSIM_PETSC(VecCreateMPI(comm,static_cast<PetscInt>(ids.size()),PETSC_DECIDE,p.put()));
        d=duplicate(p.get());w=duplicate(p.get());
        PetscScalar *a,*b,*e;
        EONSIM_PETSC(VecGetArray(p.get(),&a));EONSIM_PETSC(VecGetArray(d.get(),&b));EONSIM_PETSC(VecGetArray(w.get(),&e));
        for(std::size_t i=0;i<ids.size();++i){
            const double t=double(ids[i]%100003);
            a[i]=110.+.08*double(ids[i]%401);
            b[i]=2.+std::sin(.31*t);e[i]=std::cos(.27*t);
        }
        EONSIM_PETSC(VecRestoreArray(w.get(),&e));EONSIM_PETSC(VecRestoreArray(d.get(),&b));EONSIM_PETSC(VecRestoreArray(p.get(),&a));
    }
    std::vector<OwnedYoungCell> values(Vec x)const{
        std::vector<OwnedYoungCell> field;EONSIM_PETSC(eonopt::owned_young_from_controls(x,nullptr,ids,field));return field;
    }
    void layout(const FsiStageLinearizationView& v)const{
        shell_gate(v);
        const auto& h=*v.history;
        gate(h.owned_young_parameters&&h.local_parameter_cell_ids==ids&&h.parameter_names.empty(),"unexpected material layout");
        V parameter;EONSIM_PETSC(MatCreateVecs(h.residual_parameters,parameter.put(),nullptr));
        EONSIM_PETSC(eonopt::spatial_detail::same_layout(p.get(),parameter.get()));
    }
};

constexpr double q_weight=.03,h_weight=.002;
double objective(const FsiStageLinearizationView& v,Vec jq,Vec jh){
    if(jq){EONSIM_PETSC(VecCopy(v.stage,jq));EONSIM_PETSC(VecScale(jq,q_weight));}
    if(jh){EONSIM_PETSC(VecCopy(v.history->after,jh));EONSIM_PETSC(VecScale(jh,h_weight));}
    return .5*(q_weight*dot(v.stage,v.stage)+h_weight*dot(v.history->after,v.history->after));
}
void gate_action(const Field& f,const FsiStageLinearizationView& v,const fs::path& reference,bool store,double& max_dot,double& max_match){
    f.layout(v);
    auto& h=*v.history;
    auto y=duplicate(v.stage),x=duplicate(v.stage),z=duplicate(f.p.get()),endpoint=duplicate(h.after);
    direction(x.get(),.23);
    EONSIM_PETSC(MatMult(h.residual_parameters,f.d.get(),y.get()));
    EONSIM_PETSC(MatMultTranspose(h.residual_parameters,x.get(),z.get()));
    const double lhs=dot(y.get(),x.get()),rhs=dot(f.d.get(),z.get());
    const double error=std::abs(lhs-rhs)/std::max({1e-20,norm(y.get())*norm(x.get()),norm(f.d.get())*norm(z.get())});
    gate(error<1e-12,"owned Young residual transpose identity");max_dot=std::max(max_dot,error);
    EONSIM_PETSC(MatMult(h.endpoint_parameters,f.d.get(),endpoint.get()));
    gate(norm(endpoint.get())==0.,"unexpected direct endpoint material derivative");
    EONSIM_PETSC(MatMultTranspose(h.endpoint_parameters,h.after,z.get()));
    gate(norm(z.get())==0.,"unexpected transpose endpoint material derivative");
    const auto file=reference/("rp-"+std::to_string(v.step)+".vec");
    if(store)save(y.get(),file);
    else{
        auto target=read(y.get(),file);const double e=relative(y.get(),target.get());
        gate(e<1e-12,"stored/regenerated material action mismatch");max_match=std::max(max_match,e);
    }
}

// Recompute the tangent observation seeds and use the same native checkpoint
// reverse schedule to apply J^T W J. No dense parameter or observation matrix.
// This is a GN action, not an exact Hessian for nonzero residual.
V gauss_newton(const Field& f,const MeshPartition& mesh,Config c,const std::vector<OwnedYoungCell>& field,
               Vec input,const fs::path& root,double& quadratic){
    fresh_directory(f.comm,root);
    auto seeds=root/"seeds";fresh_directory(f.comm,seeds);
    auto d=duplicate(input,true);const double scale=norm(d.get());gate(scale>0&&std::isfinite(scale),"zero GN test direction");
    EONSIM_PETSC(VecScale(d.get(),1./scale));
    V previous;PetscInt steps=0;double energy=0.;
    solve_fsi_owned_young_history_actions(f.comm,mesh,c,field,[&](const FsiStageLinearizationView& v){
        f.layout(v);gate(v.step==++steps,"GN forward schedule");
        auto& h=*v.history;if(!previous.get())previous=duplicate(h.before);
        auto dq=duplicate(v.stage),next=duplicate(h.after);auto k=solver(v);
        eonopt::PetscTransitionSolveAudit audit;
        EONSIM_PETSC(eonopt::implicit_transition_tangent(ops(v,k.get()),previous.get(),d.get(),dq.get(),next.get(),&audit));
        energy+=q_weight*dot(dq.get(),dq.get())+h_weight*dot(next.get(),next.get());
        EONSIM_PETSC(VecScale(dq.get(),q_weight));save(dq.get(),seeds/("q-"+std::to_string(v.step)+".vec"));
        auto jh=duplicate(next.get(),true);EONSIM_PETSC(VecScale(jh.get(),h_weight));save(jh.get(),seeds/("h-"+std::to_string(v.step)+".vec"));
        previous=std::move(next);
    },true);
    auto seeded=[&](const FsiStageLinearizationView& v,Vec jq,Vec jh){
        auto a=read(v.stage,seeds/("q-"+std::to_string(v.step)+".vec")),b=read(v.history->after,seeds/("h-"+std::to_string(v.step)+".vec"));
        if(jq)EONSIM_PETSC(VecCopy(a.get(),jq));if(jh)EONSIM_PETSC(VecCopy(b.get(),jh));
        return dot(a.get(),v.stage)+dot(b.get(),v.history->after);
    };
    auto out=run(f.comm,mesh,c,root/"reverse",2,seeded,{},true,false,{},true,false,&field);
    EONSIM_PETSC(VecScale(out.gradient.get(),scale));
    quadratic=scale*scale*energy;
    const double actual=dot(input,out.gradient.get());
    gate(quadratic>0&&actual>0&&std::abs(actual-quadratic)/quadratic<1e-7,"owned material GN energy identity");
    return std::move(out.gradient);
}
void verify(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root,bool alpha){
    Field f(comm,mesh,c);auto field=f.values(f.p.get());
    PetscInt n;EONSIM_PETSC(VecGetSize(f.p.get(),&n));gate(n>2,"insufficient independent material controls");
    auto reference=root/"stored-actions";fresh_directory(comm,reference);
    double max_dot=0.,max_match=0.;
    auto stored=run(comm,mesh,c,root/"stored",2,objective,{},true,true,
        [&](const FsiStageLinearizationView& v){gate_action(f,v,reference,true,max_dot,max_match);},
        false,false,&field,f.d.get());
    auto regenerated=run(comm,mesh,c,root/"regenerated",2,objective,{},true,true,
        [&](const FsiStageLinearizationView& v){gate_action(f,v,reference,false,max_dot,max_match);},
        true,false,&field,f.d.get());
    const double grad_match=relative(regenerated.gradient.get(),stored.gradient.get());
    gate(grad_match<1e-8&&regenerated.max_plan_entries==0&&stored.max_plan_entries>0,"stored/regenerated per-cell gradient");
    const double slope=dot(regenerated.gradient.get(),f.d.get());
    const auto rel_scalar=[](double a,double b){return std::abs(a-b)/std::max({1e-15,std::abs(a),std::abs(b)});};
    const double tangent_error=rel_scalar(slope,regenerated.tangent);
    gate(tangent_error<1e-7,"owned material transient tangent/adjoint identity");

    // Independent full nonlinear perturbed trajectories, not differences
    // of the derivative action. Both directions remain distributed.
    const double eps=1e-3;
    auto plus=duplicate(f.p.get()),minus=duplicate(f.p.get());
    EONSIM_PETSC(VecWAXPY(plus.get(),eps,f.d.get(),f.p.get()));
    EONSIM_PETSC(VecWAXPY(minus.get(),-eps,f.d.get(),f.p.get()));
    auto pf=f.values(plus.get()),mf=f.values(minus.get());
    const double a=run(comm,mesh,c,root/"objective-plus",2,objective,{},false,false,{},true,false,&pf).value;
    const double b=run(comm,mesh,c,root/"objective-minus",2,objective,{},false,false,{},true,false,&mf).value;
    const double fd_error=rel_scalar((a-b)/(2*eps),slope);
    gate(fd_error<5e-5,"owned material total nonlinear objective FD");

    // Exact synthetic targets at the base: at zero residual the reduced
    // Hessian equals GN. Independent total gradients of +/- nonlinear
    // re-solves verify the vector, not just the directional quadratic.
    const auto targets=root/"regenerated";
    auto mismatch=[&](const FsiStageLinearizationView& v,Vec jq,Vec jh){
        auto q=read(v.stage,targets/("q-"+std::to_string(v.step)+".vec")),h=read(v.history->after,targets/("h-"+std::to_string(v.step)+".vec"));
        EONSIM_PETSC(VecAYPX(q.get(),-1.,v.stage));EONSIM_PETSC(VecAYPX(h.get(),-1.,v.history->after));
        const double value=.5*(q_weight*dot(q.get(),q.get())+h_weight*dot(h.get(),h.get()));
        if(jq){EONSIM_PETSC(VecCopy(q.get(),jq));EONSIM_PETSC(VecScale(jq,q_weight));}
        if(jh){EONSIM_PETSC(VecCopy(h.get(),jh));EONSIM_PETSC(VecScale(jh,h_weight));}
        return value;
    };
    double energy_d=0.,energy_w=0.;
    auto hd=gauss_newton(f,mesh,c,field,f.d.get(),root/"Hd",energy_d);
    auto hw=gauss_newton(f,mesh,c,field,f.w.get(),root/"Hw",energy_w);
    const double symmetry=rel_scalar(dot(f.w.get(),hd.get()),dot(f.d.get(),hw.get()));
    gate(symmetry<1e-6,"per-cell GN symmetry");
    // Regression for EOPT-90: absolute inner tolerances must not erase
    // otherwise nonzero small Krylov directions near outer convergence.
    double scale_error=0.;
    if(!alpha){
        auto tiny=duplicate(f.d.get(),true);EONSIM_PETSC(VecScale(tiny.get(),1e-10));
        double tiny_energy=0.;auto ht=gauss_newton(f,mesh,c,field,tiny.get(),root/"H-tiny",tiny_energy);
        EONSIM_PETSC(VecScale(ht.get(),1e10));
        scale_error=norm(hd.get())>0?relative(ht.get(),hd.get()):1.;
        gate(scale_error<1e-7,"small-direction GN homogeneity");
    }
    auto gp=run(comm,mesh,c,root/"gradient-plus",2,mismatch,{},true,false,{},true,false,&pf);
    auto gm=run(comm,mesh,c,root/"gradient-minus",2,mismatch,{},true,false,{},true,false,&mf);
    EONSIM_PETSC(VecAXPY(gp.gradient.get(),-1.,gm.gradient.get()));
    EONSIM_PETSC(VecScale(gp.gradient.get(),.5/eps));
    const double hessian_error=relative(gp.gradient.get(),hd.get());
    gate(hessian_error<5e-5,"per-cell GN vs independent nonlinear gradient FD");
    int ranks;MPI_Comm_size(comm,&ranks);
    EONSIM_PETSC(PetscPrintf(comm,"FSI_OWNED_HISTORY scheme=%s ranks=%d cells=%lld controls=%lld transpose_dot=%.17g action_match=%.17g gradient_match=%.17g tangent_error=%.17g gradient_fd=%.17g GN_symmetry=%.17g GN_fd=%.17g GN_scale=%.17g curvature=%.17g replay=%.17g stored_entries=%llu regenerated_entries=%llu PASS\n",
        alpha?"alpha":"bdf2",ranks,(long long)mesh.global_cells,(long long)n,max_dot,max_match,grad_match,tangent_error,fd_error,symmetry,hessian_error,scale_error,energy_d,
        regenerated.max_replay_error,stored.max_plan_entries,regenerated.max_plan_entries));
    report_rank_peak_rss(comm);
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=0;
    try{
        gate(argc>=4,"case, fresh directory and scheme required");auto comm=PETSC_COMM_WORLD;
        fs::path root=argv[2];fresh_directory(comm,root);
        bool alpha=std::string(argv[3])=="alpha";gate(alpha||std::string(argv[3])=="bdf2","unknown material history scheme");
        auto c=fixture_config(argv[1],root/"unused.vtu");c.fsi.steps=4;c.fsi.solid_law=SolidLaw::neo_hookean;
        c.time_integration.scheme=alpha?TimeScheme::generalized_alpha:TimeScheme::bdf2;c.time_integration.rho_infinity=.5;
        EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free","true"));
        EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc","true"));
        auto mesh=partition(comm,c,root);verify(comm,mesh,c,root,alpha);
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';rc=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
