#include "action_fixture.hpp"
#include "owned_material_bridge.hpp"
#include <eonopt/petsc_material_inverse.hpp>
#include <eonopt/petsc_trust_newton.hpp>
#include <eonopt/petsc_ritz_inverse.hpp>
#include <eonopt/petsc_prior_woodbury.hpp>
#include <eonopt/petsc_posterior.hpp>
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
               Vec input,const fs::path& root,double& quadratic,bool train_odd=false,bool require_positive=true){
    fresh_directory(f.comm,root);
    auto seeds=root/"seeds";fresh_directory(f.comm,seeds);
    auto d=duplicate(input,true);const double scale=norm(d.get());gate(std::isfinite(scale),"nonfinite GN direction");
    if(scale==0.){gate(!require_positive,"zero GN test direction");quadratic=0.;return duplicate(input); }
    EONSIM_PETSC(VecScale(d.get(),1./scale));
    V previous;PetscInt steps=0;double energy=0.;
    solve_fsi_owned_young_history_actions(f.comm,mesh,c,field,[&](const FsiStageLinearizationView& v){
        f.layout(v);gate(v.step==++steps,"GN forward schedule");
        auto& h=*v.history;if(!previous.get())previous=duplicate(h.before);
        auto dq=duplicate(v.stage),next=duplicate(h.after);auto k=solver(v);
        eonopt::PetscTransitionSolveAudit audit;
        EONSIM_PETSC(eonopt::implicit_transition_tangent(ops(v,k.get()),previous.get(),d.get(),dq.get(),next.get(),&audit));
        const double active=train_odd&&v.step%2==0?0.:1.;
        energy+=active*(q_weight*dot(dq.get(),dq.get())+h_weight*dot(next.get(),next.get()));
        EONSIM_PETSC(VecScale(dq.get(),active*q_weight));save(dq.get(),seeds/("q-"+std::to_string(v.step)+".vec"));
        auto jh=duplicate(next.get(),true);EONSIM_PETSC(VecScale(jh.get(),active*h_weight));save(jh.get(),seeds/("h-"+std::to_string(v.step)+".vec"));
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
    if(require_positive)gate(quadratic>0&&actual>0&&std::abs(actual-quadratic)/quadratic<1e-7,"owned material GN energy identity");
    else {
        // The data-only GN can have an exact nullspace; the regularized
        // optimizer adds a strictly positive prior separately.
        const double tolerance=1e-7*std::max(quadratic,1e-16*scale*scale);
        gate(quadratic>=0.&&std::isfinite(actual)&&actual>=-tolerance&&std::abs(actual-quadratic)<=tolerance,"material data GN energy identity");
    }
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

// New regularized inverse using physical E=100*z or E=100*B*z, with
// all controls distributed. A deterministic synthetic reference is used;
// regularized solutions need not recover every independent true cell value.
void inverse(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root,bool basis_mode){
    using namespace eonopt;
    using eonopt::spatial_detail::MatWork;
    Field f(comm,mesh,c);
    V x,truth;MatWork B,N,Q;
    // Build smooth target in physical axial position, not arbitrary ID order.
    std::vector<double> centers;double xmin=std::numeric_limits<double>::infinity(),xmax=-xmin;
    for(const auto& cell:mesh.cells)if(cell.physical_tag==c.fsi.domains.solid_region){
        double xc=0.;for(auto node:cell.nodes)xc+=mesh.nodes[node].position[0]/4.;
        centers.push_back(xc);xmin=std::min(xmin,xc);xmax=std::max(xmax,xc);
    }
    double gl,gh;MPI_Allreduce(&xmin,&gl,1,MPI_DOUBLE,MPI_MIN,comm);MPI_Allreduce(&xmax,&gh,1,MPI_DOUBLE,MPI_MAX,comm);
    gate(gh>gl&&centers.size()==f.ids.size(),"invalid axial material geometry");
    for(auto& t:centers)t=std::clamp((t-gl)/(gh-gl),0.,1.);
    if(basis_mode){
        EONSIM_PETSC(VecCreateMPI(comm,PETSC_DECIDE,4,x.put()));
        std::vector<SpatialBasisRow> rows;
        for(double t:centers){
            const auto i=std::min<PetscInt>(2,static_cast<PetscInt>(3*t));const double s=3*t-i;
            rows.push_back({{i,1.-s},{i+1,s}});
        }
        EONSIM_PETSC(create_spatial_basis(x.get(),rows,&B.v));
    }else x=duplicate(f.p.get());
    truth=duplicate(f.p.get());PetscScalar* values;
    EONSIM_PETSC(VecGetArray(truth.get(),&values));
    for(std::size_t i=0;i<centers.size();++i)values[i]=100.*(1.08+.26*centers[i]);
    EONSIM_PETSC(VecRestoreArray(truth.get(),&values));
    auto map=[&](Vec p){
        auto out=duplicate(f.p.get());
        if(B.v)EONSIM_PETSC(MatMult(B.v,p,out.get()));else EONSIM_PETSC(VecCopy(p,out.get()));
        EONSIM_PETSC(VecScale(out.get(),100.));return out;
    };
    auto pull=[&](Vec field,Vec out){
        if(B.v)EONSIM_PETSC(MatMultTranspose(B.v,field,out));else EONSIM_PETSC(VecCopy(field,out));
        EONSIM_PETSC(VecScale(out,100.));
    };
    const auto target=root/"observations";fresh_directory(comm,target);
    auto true_field=f.values(truth.get());
    solve_fsi_owned_young_history_actions(comm,mesh,c,true_field,[&](const FsiStageLinearizationView& v){
        f.layout(v);save(v.stage,target/("q-"+std::to_string(v.step)+".vec"));
        save(v.history->after,target/("h-"+std::to_string(v.step)+".vec"));
    },true);
    auto mismatch=[&](bool held){
        return [&,held](const FsiStageLinearizationView& v,Vec jq,Vec jh){
            if((v.step%2==0)!=held){if(jq)EONSIM_PETSC(VecSet(jq,0.));if(jh)EONSIM_PETSC(VecSet(jh,0.));return 0.;}
            auto q=read(v.stage,target/("q-"+std::to_string(v.step)+".vec")),h=read(v.history->after,target/("h-"+std::to_string(v.step)+".vec"));
            EONSIM_PETSC(VecAYPX(q.get(),-1.,v.stage));EONSIM_PETSC(VecAYPX(h.get(),-1.,v.history->after));
            const double value=.5*(q_weight*dot(q.get(),q.get())+h_weight*dot(h.get(),h.get()));
            if(jq){EONSIM_PETSC(VecCopy(q.get(),jq));EONSIM_PETSC(VecScale(jq,q_weight));}
            if(jh){EONSIM_PETSC(VecCopy(h.get(),jh));EONSIM_PETSC(VecScale(jh,h_weight));}
            return value;
        };
    };
    std::size_t evals=0,actions=0;double composition_error=0.,composition_dot=0.;
    auto data_value=[&](Vec p,Vec gradient,bool held,bool check_chain=false){
        auto material=map(p);auto field=f.values(material.get());
        auto check=[&](const FsiStageLinearizationView& v){
            if(!check_chain||!B.v||v.step!=1)return;
            PetscRightComposition chain;EONSIM_PETSC(chain.initialize(v.history->residual_parameters,B.v));
            auto d=duplicate(p),y=duplicate(v.stage),ref=duplicate(v.stage),a=duplicate(v.stage),z=duplicate(p);
            direction(d.get(),.21);direction(a.get(),.23);
            auto bd=duplicate(f.p.get());EONSIM_PETSC(MatMult(B.v,d.get(),bd.get()));
            EONSIM_PETSC(MatMult(v.history->residual_parameters,bd.get(),ref.get()));
            EONSIM_PETSC(MatMult(chain.get(),d.get(),y.get()));
            composition_error=relative(y.get(),ref.get());
            EONSIM_PETSC(MatMultTranspose(chain.get(),a.get(),z.get()));
            composition_dot=std::abs(dot(y.get(),a.get())-dot(d.get(),z.get()))/std::max({1e-20,norm(y.get())*norm(a.get()),norm(d.get())*norm(z.get())});
            gate(composition_error<1e-12&&composition_dot<1e-12,"actual material basis composition");
        };
        auto out=run(comm,mesh,c,root/("eval-"+std::to_string(++evals)),2,mismatch(held),{},gradient!=nullptr,false,check,true,false,&field);
        if(gradient)pull(out.gradient.get(),gradient);return out.value;
    };
    auto data_hessian=[&](Vec p,Vec d,Vec y){
        auto material=map(p),direction_field=map(d);auto field=f.values(material.get());
        double quadratic=0.;
        auto h=gauss_newton(f,mesh,c,field,direction_field.get(),root/("hessian-"+std::to_string(++actions)),quadratic,true,false);
        pull(h.get(),y);
    };
    EONSIM_PETSC(VecSet(x.get(),1.45));
    auto lower=duplicate(x.get()),upper=duplicate(x.get()),mean=duplicate(x.get()),g=duplicate(x.get()),ones=duplicate(x.get()),h0=duplicate(x.get());
    EONSIM_PETSC(VecSet(lower.get(),.75));EONSIM_PETSC(VecSet(upper.get(),1.75));EONSIM_PETSC(VecSet(mean.get(),1.18));EONSIM_PETSC(VecSet(ones.get(),1.));
    // Freeze a prior strength from the initial data curvature in a uniform
    // direction, before optimization. This is a declared synthetic tuning
    // rule, not statistical calibration or a truth-dependent prior.
    data_hessian(x.get(),ones.get(),h0.get());
    const double alpha=std::max(1e-9,.25*dot(ones.get(),h0.get())/dot(ones.get(),ones.get()));
    PetscInt n,np,lo,hi;EONSIM_PETSC(VecGetSize(x.get(),&n));EONSIM_PETSC(VecGetLocalSize(x.get(),&np));EONSIM_PETSC(VecGetOwnershipRange(x.get(),&lo,&hi));
    if(B.v){
        EONSIM_PETSC(MatCreateAIJ(comm,np,np,n,n,1,nullptr,0,nullptr,&Q.v));
        for(PetscInt i=lo;i<hi;++i)EONSIM_PETSC(MatSetValue(Q.v,i,i,alpha,INSERT_VALUES));
        EONSIM_PETSC(MatAssemblyBegin(Q.v,MAT_FINAL_ASSEMBLY));EONSIM_PETSC(MatAssemblyEnd(Q.v,MAT_FINAL_ASSEMBLY));
    }else{
        // Each owned solid cell inserts four vertex incidences. Shared
        // vertices are assembled on their PETSc node owner, including
        // cross-rank adjacency; no replicated connectivity.
        EONSIM_PETSC(MatCreateAIJ(comm,static_cast<PetscInt>(mesh.owned_nodes),np,static_cast<PetscInt>(mesh.global_nodes),n,0,nullptr,0,nullptr,&N.v));
        EONSIM_PETSC(MatSetOption(N.v,MAT_NEW_NONZERO_ALLOCATION_ERR,PETSC_FALSE));
        PetscInt col=lo;
        for(const auto& cell:mesh.cells)if(cell.physical_tag==c.fsi.domains.solid_region){
            for(auto node:cell.nodes)EONSIM_PETSC(MatSetValue(N.v,static_cast<PetscInt>(mesh.algebra_ids[node]),col,1.,INSERT_VALUES));
            ++col;
        }
        gate(col==hi,"incidence material column ordering");
        EONSIM_PETSC(MatAssemblyBegin(N.v,MAT_FINAL_ASSEMBLY));EONSIM_PETSC(MatAssemblyEnd(N.v,MAT_FINAL_ASSEMBLY));
        EONSIM_PETSC(create_incidence_graph_prior(N.v,alpha,.05*alpha,&Q.v));
    }
    PetscQuadraticPrior prior;EONSIM_PETSC(prior.initialize(Q.v,mean.get()));
    PetscShiftedRitzInverse ritz;auto mode=duplicate(x.get()),hm=duplicate(x.get());double lambda=0.,ritz_residual=0.;
    if(B.v){
        // One-mode Rayleigh-Ritz subspace from H_data*1 at the initial
        // point; frozen shifted inverse with Q=alpha I. This is an SPD
        // approximation, not a general prior-whitened low-rank solve.
        const double hn=norm(h0.get());gate(hn>0.,"empty data curvature mode");
        EONSIM_PETSC(VecCopy(h0.get(),mode.get()));EONSIM_PETSC(VecScale(mode.get(),1./hn));
        data_hessian(x.get(),mode.get(),hm.get());lambda=dot(mode.get(),hm.get());
        gate(lambda>0.,"nonpositive data Ritz value");
        EONSIM_PETSC(VecAXPY(hm.get(),-lambda,mode.get()));ritz_residual=norm(hm.get())/lambda;
        EONSIM_PETSC(ritz.initialize(x.get(),alpha,{mode.get()},{lambda}));
    }
    auto value_gradient=[&](Vec p,PetscReal* out,Vec gradient)->PetscErrorCode{
        try{*out=data_value(p,gradient,false);return prior.add_value_gradient(p,out,gradient);}
        catch(const std::exception& e){SETERRQ(comm,PETSC_ERR_LIB,"%s",e.what());}
        catch(...){SETERRQ(comm,PETSC_ERR_LIB,"material inverse objective failed");}
    };
    PetscTrustAction hv=[&](Vec p,Vec d,Vec y)->PetscErrorCode{
        try{data_hessian(p,d,y);return prior.add_action(d,y);}
        catch(const std::exception& e){SETERRQ(comm,PETSC_ERR_LIB,"%s",e.what());}
        catch(...){SETERRQ(comm,PETSC_ERR_LIB,"material inverse Hessian failed");}
    };
    PetscTrustAction pc=[&](Vec,Vec d,Vec y)->PetscErrorCode{
        return B.v?MatMult(ritz.get(),d,y):prior.diagonal_inverse(d,y);
    };
    PetscReal initial=data_value(x.get(),g.get(),false,true);EONSIM_PETSC(prior.add_value_gradient(x.get(),&initial,g.get()));
    const double held_initial=data_value(x.get(),nullptr,true);PetscReal g0;EONSIM_PETSC(VecNorm(g.get(),NORM_INFINITY,&g0));
    gate(initial>0&&held_initial>0&&g0>0,"invalid inverse initial state");
    // Independent full nonlinear regularized directional FD at the initial
    // point (including B and the prior chain); no reuse of analytic gradient.
    auto dp=duplicate(x.get()),dm=duplicate(x.get()),d=duplicate(x.get());
    direction(d.get(),.17);EONSIM_PETSC(VecWAXPY(dp.get(),1e-4,d.get(),x.get()));EONSIM_PETSC(VecWAXPY(dm.get(),-1e-4,d.get(),x.get()));
    PetscReal jp=data_value(dp.get(),nullptr,false),jm=data_value(dm.get(),nullptr,false);
    EONSIM_PETSC(prior.add_value_gradient(dp.get(),&jp));EONSIM_PETSC(prior.add_value_gradient(dm.get(),&jm));
    const double slope=dot(g.get(),d.get()),fd=(jp-jm)/2e-4;
    const double fd_error=std::abs(fd-slope)/std::max({1e-14,std::abs(fd),std::abs(slope)});
    gate(fd_error<5e-5,"regularized inverse objective gradient FD");
    auto initial_field=map(x.get());const double field_initial=relative(initial_field.get(),truth.get());
    PetscTrustOptions opt;opt.initial_radius=std::min(4.,.5*std::sqrt(double(n)));opt.max_radius=10.;
    opt.gradient_tolerance=std::max(1e-10,1e-4*g0);opt.cg_relative_tolerance=.1;opt.max_cg_iterations=10;opt.max_iterations=20;opt.max_evaluations=21;opt.max_actions=180;
    const auto previous_evals=evals,previous_actions=actions;
    PetscTrustResult result;EONSIM_PETSC(distributed_trust_newton(x.get(),lower.get(),upper.get(),value_gradient,hv,&result,opt,pc));
    gate(result.evaluations==static_cast<PetscInt>(evals-previous_evals)&&result.actions==static_cast<PetscInt>(actions-previous_actions),"inverse callback accounting");
    PetscReal final;EONSIM_PETSC(value_gradient(x.get(),&final,g.get()));
    auto projected=duplicate(x.get());EONSIM_PETSC(VecWAXPY(projected.get(),-1.,g.get(),x.get()));
    EONSIM_PETSC(VecPointwiseMax(projected.get(),projected.get(),lower.get()));EONSIM_PETSC(VecPointwiseMin(projected.get(),projected.get(),upper.get()));
    EONSIM_PETSC(VecAXPY(projected.get(),-1.,x.get()));PetscReal kkt;EONSIM_PETSC(VecNorm(projected.get(),NORM_INFINITY,&kkt));
    const double held=data_value(x.get(),nullptr,true);auto final_field=map(x.get());const double field_error=relative(final_field.get(),truth.get());
    EONSIM_PETSC(PetscPrintf(comm,"FSI_REGULARIZED_MATERIAL basis=%d controls=%lld alpha=%.17g initial=%.17g final=%.17g KKT=%.17g tolerance=%.17g held_initial=%.17g held_final=%.17g field_initial=%.17g field_final=%.17g FD=%.17g chain=%.17g transpose=%.17g ritz_value=%.17g ritz_residual=%.17g evaluations=%d actions=%d pc_actions=%d stop=%d\n",
        int(basis_mode),(long long)n,alpha,(double)initial,(double)final,(double)kkt,(double)opt.gradient_tolerance,held_initial,held,field_initial,field_error,fd_error,composition_error,composition_dot,lambda,ritz_residual,
        (int)result.evaluations,(int)result.actions,(int)result.pc_actions,(int)result.stop));
    gate(result.stop==PetscTrustStop::stationary&&kkt<=opt.gradient_tolerance&&std::abs(final-result.value)<=1e-10*std::max(1.,std::abs(final))&&
        final<initial&&held<held_initial&&field_error<field_initial&&result.pc_actions>0,"regularized material inverse acceptance");
    report_rank_peak_rss(comm);
}


// Local Gaussian material uncertainty at a fixed synthetic FSI trajectory.
// The diagonal prior is deliberately nonuniform, and its strength is a
// declared synthetic choice, not an estimated physiological covariance.
struct PosteriorOperator {
    std::function<PetscErrorCode(Vec,Vec)> apply;
    static PetscErrorCode multiply(Mat matrix,Vec x,Vec y){
        PetscFunctionBeginUser;void* raw=nullptr;PetscCall(MatShellGetContext(matrix,&raw));
        PetscCall(static_cast<PosteriorOperator*>(raw)->apply(x,y));PetscFunctionReturn(0);
    }
};
void posterior(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root){
    using namespace eonopt;
    using eonopt::spatial_detail::MatWork;
    Field f(comm,mesh,c);const auto field=f.values(f.p.get());
    PetscInt n,np,lo,hi;EONSIM_PETSC(VecGetSize(f.p.get(),&n));EONSIM_PETSC(VecGetLocalSize(f.p.get(),&np));
    EONSIM_PETSC(VecGetOwnershipRange(f.p.get(),&lo,&hi));gate(n>2,"insufficient material posterior controls");
    auto uniform=duplicate(f.p.get()),mode=duplicate(f.p.get()),hm=duplicate(f.p.get()),g0=duplicate(f.p.get()),g1=duplicate(f.p.get());
    auto estimate=duplicate(f.p.get()),se=duplicate(f.p.get()),work=duplicate(f.p.get());
    EONSIM_PETSC(VecSet(uniform.get(),1./std::sqrt(double(n))));
    std::size_t actions=0;
    auto data_action=[&](Vec input,Vec output){
        double q=0.;auto h=gauss_newton(f,mesh,c,field,input,root/("posterior-H-"+std::to_string(++actions)),q,false,false);
        EONSIM_PETSC(VecCopy(h.get(),output));
    };
    data_action(uniform.get(),mode.get());
    const double norm_mode=norm(mode.get());gate(norm_mode>0.,"empty posterior curvature mode");
    EONSIM_PETSC(VecScale(mode.get(),1./norm_mode));data_action(mode.get(),hm.get());
    const double lambda=dot(mode.get(),hm.get());gate(lambda>0.&&std::isfinite(lambda),"invalid posterior Ritz value");
    EONSIM_PETSC(VecAXPY(hm.get(),-lambda,mode.get()));
    const double ritz_residual=norm(hm.get())/lambda;
    const double alpha=std::max(1e-4,10.*lambda);
    MatWork Q,S,H;
    EONSIM_PETSC(MatCreateAIJ(comm,np,np,n,n,1,nullptr,0,nullptr,&Q.v));
    EONSIM_PETSC(MatCreateAIJ(comm,np,np,n,n,1,nullptr,0,nullptr,&S.v));
    // Local axial locations are used for a physical mean and axial contrast.
    std::vector<double> centers;
    double xmin=std::numeric_limits<double>::infinity(),xmax=-xmin;
    for(const auto& cell:mesh.cells)if(cell.physical_tag==c.fsi.domains.solid_region){
        double x=0.;for(auto node:cell.nodes)x+=mesh.nodes[node].position[0]/4.;
        centers.push_back(x);xmin=std::min(xmin,x);xmax=std::max(xmax,x);
    }
    double a,b;MPI_Allreduce(&xmin,&a,1,MPI_DOUBLE,MPI_MIN,comm);MPI_Allreduce(&xmax,&b,1,MPI_DOUBLE,MPI_MAX,comm);
    gate(b>a&&centers.size()==f.ids.size(),"invalid posterior axial geometry");
    for(PetscInt i=lo;i<hi;++i){
        const double t=std::clamp((centers[static_cast<std::size_t>(i-lo)]-a)/(b-a),0.,1.);
        const double q=alpha*(1.+.5*t);
        EONSIM_PETSC(MatSetValue(Q.v,i,i,q,INSERT_VALUES));EONSIM_PETSC(MatSetValue(S.v,i,i,1./q,INSERT_VALUES));
        EONSIM_PETSC(VecSetValue(g0.get(),i,1./n,INSERT_VALUES));EONSIM_PETSC(VecSetValue(g1.get(),i,(2*t-1.)/n,INSERT_VALUES));
    }
    for(Mat m:{Q.v,S.v}){EONSIM_PETSC(MatAssemblyBegin(m,MAT_FINAL_ASSEMBLY));EONSIM_PETSC(MatAssemblyEnd(m,MAT_FINAL_ASSEMBLY));}
    for(Vec g:{g0.get(),g1.get()}){EONSIM_PETSC(VecAssemblyBegin(g));EONSIM_PETSC(VecAssemblyEnd(g));}
    PosteriorOperator context{[&](Vec x,Vec y)->PetscErrorCode{
        try{data_action(x,y);EONSIM_PETSC(MatMult(Q.v,x,work.get()));EONSIM_PETSC(VecAXPY(y,1.,work.get()));return 0;}
        catch(const std::exception& e){SETERRQ(comm,PETSC_ERR_LIB,"%s",e.what());}
        catch(...){SETERRQ(comm,PETSC_ERR_LIB,"material posterior precision failed");}
    }};
    EONSIM_PETSC(MatCreateShell(comm,np,np,n,n,&context,&H.v));
    EONSIM_PETSC(MatShellSetOperation(H.v,MATOP_MULT,(void(*)(void))PosteriorOperator::multiply));
    EONSIM_PETSC(MatShellSetOperation(H.v,MATOP_MULT_TRANSPOSE,(void(*)(void))PosteriorOperator::multiply));
    PetscPriorWoodburyInverse pc;EONSIM_PETSC(pc.initialize(S.v,{mode.get()},{lambda}));
    PetscPrecisionOptions options;options.rtol=1e-7;options.max_iterations=30;
    std::vector<std::vector<double>> covariance;PetscPosteriorAudit functional,diagonal;
    EONSIM_PETSC(spatial_posterior_covariance(H.v,{g0.get(),g1.get()},covariance,options,&functional,nullptr,pc.get(),1e-6));
    for(int j=0;j<2;++j){
        auto g=j==0?g0.get():g1.get();EONSIM_PETSC(MatMult(S.v,g,work.get()));
        const double upper=dot(g,work.get());
        gate(covariance[j][j]>0.&&covariance[j][j]<=upper*(1.+1e-6),"posterior functional prior variance bound");
    }
    gate(covariance[0][0]*covariance[1][1]>=covariance[0][1]*covariance[0][1],"posterior functional PSD gate");
    // Four probes exercise the real FSI path, not a statistical precision
    // qualification. The larger analytic algebra test checks estimator accuracy.
    EONSIM_PETSC(spatial_posterior_diagonal(H.v,estimate.get(),se.get(),4,20261213,options,&diagonal,nullptr,pc.get(),&f.ids));
    PetscReal max_se,min_estimate;EONSIM_PETSC(VecNorm(se.get(),NORM_INFINITY,&max_se));EONSIM_PETSC(VecMin(estimate.get(),nullptr,&min_estimate));
    gate(std::isfinite(max_se)&&std::isfinite(min_estimate)&&functional.solves==2&&diagonal.solves==4,"posterior receipt");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_MATERIAL_POSTERIOR controls=%lld mean_variance=%.17g contrast_variance=%.17g covariance=%.17g symmetry=%.17g min_diagonal_estimate=%.17g max_sampling_se=%.17g max_residual_ratio=%.17g prior_alpha=%.17g ritz_value=%.17g ritz_residual=%.17g probes=%llu actions=%llu PASS\n",
        (long long)n,covariance[0][0],covariance[1][1],covariance[0][1],functional.symmetry_error,(double)min_estimate,(double)max_se,
        (double)std::max(functional.max_residual_ratio,diagonal.max_residual_ratio),alpha,lambda,ritz_residual,diagonal.solves,(unsigned long long)actions));
}

}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=0;
    try{
        gate(argc>=4,"case, fresh directory and scheme required");auto comm=PETSC_COMM_WORLD;
        fs::path root=argv[2];fresh_directory(comm,root);
        const std::string mode=argv[3];bool alpha=mode=="alpha";gate(alpha||mode=="bdf2"||mode=="inverse-cell"||mode=="inverse-basis"||mode=="posterior"||mode=="tensor-bdf2","unknown material history scheme");
        auto c=fixture_config(argv[1],root/"unused.vtu");c.fsi.steps=4;c.fsi.solid_law=SolidLaw::neo_hookean;
        c.time_integration.scheme=alpha?TimeScheme::generalized_alpha:TimeScheme::bdf2;c.time_integration.rho_infinity=.5;
        // New compatibility gate after merging MOPT: the reference ALE
        // diffusion is frozen, while material E is differentiated.
        if(mode=="tensor-bdf2"){
            c.fsi.mesh_elasticity_poisson.reset();
            c.fsi.mesh_diffusion_power=.5;
            c.fsi.mesh_diffusion_tensor=Space3::Tensor<double>{{2.,.2,0.,.2,1.3,.1,0.,.1,.8}};
        }
        EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free","true"));
        EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc","true"));
        auto mesh=partition(comm,c,root);
        if(mode=="inverse-cell"||mode=="inverse-basis")inverse(comm,mesh,c,root,mode=="inverse-basis");
        else if(mode=="posterior")posterior(comm,mesh,c,root);
        else verify(comm,mesh,c,root,alpha);
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';rc=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
