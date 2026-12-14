#include "action_fixture.hpp"
#include <eonopt/laplace.hpp>
#include <eonopt/petsc_trust_newton.hpp>
#include <eonopt/hpc_backends.hpp>
#include <limits>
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
    bool train_odd=false,physical_pc=false;double relative_noise=0.,max_linear_residual=0.;PetscInt max_linear_iterations=0;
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
            if(train_odd&&v.step%2!=0&&relative_noise>0.){
                auto noisy=duplicate(v.stage,true);PetscInt begin,end;PetscScalar* values;
                EONSIM_PETSC(VecGetOwnershipRange(noisy.get(),&begin,&end));EONSIM_PETSC(VecGetArray(noisy.get(),&values));
                for(PetscInt i=begin;i<end;++i)values[i-begin]*=1.+relative_noise*std::sin(.71*double(i)+.39*double(v.step));
                EONSIM_PETSC(VecRestoreArray(noisy.get(),&values));save(noisy.get(),path/("q-"+std::to_string(v.step)+".vec"));
            }else save(v.stage,path/("q-"+std::to_string(v.step)+".vec"));
        });
    }
    double evaluate(const std::vector<double>& z,Vec gradient){
        auto c=truth;c.fsi.young_groups[0].value=lo+span*z[0];c.fsi.young_groups[1].value=lo+span*z[1];
        auto cost=[&](const FsiStageLinearizationView& v,Vec jq,Vec jh){
            if(train_odd&&v.step%2==0){if(jq)EONSIM_PETSC(VecSet(jq,0.));if(jh)EONSIM_PETSC(VecSet(jh,0.));return 0.;}
            auto target=read(v.stage,root/"observations"/("q-"+std::to_string(v.step)+".vec"));
            auto r=duplicate(v.stage),w=duplicate(v.stage);
            EONSIM_PETSC(VecWAXPY(r.get(),-1.,target.get(),v.stage));EONSIM_PETSC(VecPointwiseMult(w.get(),weight.get(),r.get()));
            if(jq)EONSIM_PETSC(VecCopy(w.get(),jq));if(jh)EONSIM_PETSC(VecSet(jh,0));
            return .5*dot(r.get(),w.get());
        };
        auto a=run(comm,mesh,c,root/("eval-"+std::to_string(++evaluations)),2,cost,{0,0,0,0,0},gradient!=nullptr,false,{},true,physical_pc);
        max_linear_residual=std::max(max_linear_residual,(double)a.linear.max_relative_residual);
        max_linear_iterations=std::max(max_linear_iterations,a.linear.max_iterations);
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
    // Native partial assembly uses its own cached solid action kernel.
    // Reuse the new heterogeneous case (not an old homogeneous benchmark).
    EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_partial_assembly","true"));
    double cached=0;
    solve_fsi_history_recomputed_actions(comm,mesh,c,[&](const FsiStageLinearizationView& v){compare_columns(v,ref,false);cached+=cost(v,nullptr,nullptr);});
    EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_partial_assembly","false"));
    gate(std::abs(cached-value)<1e-9*std::max(1.,std::abs(value)),"heterogeneous cached primal difference");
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
    catch(const std::runtime_error& e){rejected=std::string(e.what()).find("Checkpoint mesh/partition/physics mismatch")!=std::string::npos;}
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
// At the exact synthetic observation, the residual is zero, so the full
// least-squares Hessian equals Gauss-Newton. Use tangent observation seeds
// and a separate callback-local reverse run, with no dense Hessian or tape.
struct GaussNewton{
    MPI_Comm comm;const MeshPartition& mesh;Config c;fs::path root;
    double weight=.03,endpoint=.002,prior=1e-6;
    Vec observation_weight=nullptr;bool train_odd=false,physical_pc=false;
    double max_linear_residual=0.;PetscInt max_linear_iterations=0;
    void targets(){
        auto path=root/"targets";fresh_directory(comm,path);
        solve_fsi_history_recomputed_actions(comm,mesh,c,[&](const FsiStageLinearizationView& v){
            save(v.stage,path/("q-"+std::to_string(v.step)+".vec"));
            save(v.history->after,path/("h-"+std::to_string(v.step)+".vec"));
        });
    }
    std::vector<double> apply(const std::vector<double>& direction,const fs::path& path){
        fresh_directory(comm,path);auto seed=path/"seeds";fresh_directory(comm,seed);
        V old,p;double quadratic=0;
        solve_fsi_history_recomputed_actions(comm,mesh,c,[&](const FsiStageLinearizationView& v){
            shell_gate(v);const auto& h=*v.history;
            if(!old.get()){old=duplicate(h.before);EONSIM_PETSC(MatCreateVecs(h.residual_parameters,p.put(),nullptr));fill(p.get(),direction);}
            auto dq=duplicate(v.stage),next=duplicate(h.after);eonopt::PetscCoupledSweepPC physics;auto k=solver(v,physical_pc?&physics:nullptr);eonopt::PetscTransitionSolveAudit audit;
            EONSIM_PETSC(eonopt::implicit_transition_tangent(ops(v,k.get()),old.get(),p.get(),dq.get(),next.get(),&audit));
            max_linear_residual=std::max(max_linear_residual,(double)audit.max_relative_residual);
            max_linear_iterations=std::max(max_linear_iterations,audit.max_iterations);
            const double active=train_odd&&v.step%2==0?0.:1.;
            auto weighted=duplicate(dq.get(),true);
            if(observation_weight)EONSIM_PETSC(VecPointwiseMult(weighted.get(),dq.get(),observation_weight));
            else EONSIM_PETSC(VecScale(weighted.get(),weight));
            EONSIM_PETSC(VecScale(weighted.get(),active));
            quadratic+=dot(dq.get(),weighted.get())+active*endpoint*dot(next.get(),next.get());
            save(weighted.get(),seed/("q-"+std::to_string(v.step)+".vec"));
            auto jh=duplicate(next.get(),true);EONSIM_PETSC(VecScale(jh.get(),active*endpoint));save(jh.get(),seed/("h-"+std::to_string(v.step)+".vec"));
            old=std::move(next);
        });
        auto seeded=[&](const FsiStageLinearizationView& v,Vec jq,Vec jh){
            auto a=read(v.stage,seed/("q-"+std::to_string(v.step)+".vec")),b=read(v.history->after,seed/("h-"+std::to_string(v.step)+".vec"));
            if(jq)EONSIM_PETSC(VecCopy(a.get(),jq));if(jh)EONSIM_PETSC(VecCopy(b.get(),jh));
            return dot(a.get(),v.stage)+dot(b.get(),v.history->after);
        };
        auto out=run(comm,mesh,c,path/"reverse",2,seeded,direction,true,false,{},true,physical_pc);
        max_linear_residual=std::max(max_linear_residual,(double)out.linear.max_relative_residual);
        max_linear_iterations=std::max(max_linear_iterations,out.linear.max_iterations);
        auto g=gather_parameters(out.gradient.get());
        for(std::size_t i=0;i<g.size();++i){g[i]+=prior*direction[i];quadratic+=prior*direction[i]*direction[i];}
        const double q=std::inner_product(g.begin(),g.end(),direction.begin(),0.);
        if(!(q>0&&std::abs(q-quadratic)<1e-9*std::max(1.,quadratic)))
            EONSIM_PETSC(PetscPrintf(comm,"FSI_GN_QUADRATIC_FAILURE q=%.17g tangent_energy=%.17g prior=%.17g direction_norm=%.17g\n",
                q,quadratic,prior,std::sqrt(std::inner_product(direction.begin(),direction.end(),direction.begin(),0.))));
        gate(q>0&&std::abs(q-quadratic)<1e-9*std::max(1.,quadratic),"FSI Gauss-Newton quadratic identity");
        return g;
    }
    std::vector<double> gradient(const std::vector<double>& p,const fs::path& path){
        auto cost=[&](const FsiStageLinearizationView& v,Vec jq,Vec jh){
            auto a=read(v.stage,root/"targets"/("q-"+std::to_string(v.step)+".vec")),b=read(v.history->after,root/"targets"/("h-"+std::to_string(v.step)+".vec"));
            EONSIM_PETSC(VecAYPX(a.get(),-1.,v.stage));EONSIM_PETSC(VecAYPX(b.get(),-1.,v.history->after));
            double value=.5*weight*dot(a.get(),a.get())+.5*endpoint*dot(b.get(),b.get());
            if(jq){EONSIM_PETSC(VecCopy(a.get(),jq));EONSIM_PETSC(VecScale(jq,weight));}
            if(jh){EONSIM_PETSC(VecCopy(b.get(),jh));EONSIM_PETSC(VecScale(jh,endpoint));}return value;
        };
        auto out=run(comm,mesh,set(c,p),path,2,cost,{0,0,0,0,0},true,false,{},true);
        auto g=gather_parameters(out.gradient.get()),base=physical(c);for(std::size_t i=0;i<g.size();++i)g[i]+=prior*(p[i]-base[i]);return g;
    }
};
void hessian(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root){
    GaussNewton gn{comm,mesh,c,root};gn.targets();
    std::vector<double> v{3.,.04,.08,-6.,8.},w{-4.,-.06,.05,7.,3.};
    auto hv=gn.apply(v,root/"Hv"),hw=gn.apply(w,root/"Hw");
    const double l=std::inner_product(w.begin(),w.end(),hv.begin(),0.),r=std::inner_product(v.begin(),v.end(),hw.begin(),0.);
    double sym=std::abs(l-r)/std::max({1e-10,std::abs(l),std::abs(r)});gate(sym<1e-8,"FSI Gauss-Newton symmetry");
    auto p=physical(c),plus=p,minus=p;const double eps=1e-4;
    for(std::size_t i=0;i<p.size();++i){plus[i]+=eps*v[i];minus[i]-=eps*v[i];}
    auto gp=gn.gradient(plus,root/"gradient-plus"),gm=gn.gradient(minus,root/"gradient-minus");
    double error=0,scale=0;
    for(std::size_t i=0;i<p.size();++i){double fd=(gp[i]-gm[i])/(2*eps);error+=std::pow(hv[i]-fd,2);scale+=fd*fd;}
    error=std::sqrt(error/std::max(1e-30,scale));
    EONSIM_PETSC(PetscPrintf(comm,"FSI_FIELD_GAUSS_NEWTON dimension=%d symmetry=%.17g gradient_fd_relative=%.17g positive_curvature=%.17g PASS\n",
        (int)p.size(),sym,error,std::inner_product(hv.begin(),hv.end(),v.begin(),0.)));
    gate(error<5e-5,"FSI field Gauss-Newton vs full nonlinear gradient FD at zero residual");
}
// Distinct audit of the posterior functional variance: construct a small dense
// reference only in this test. The precision solver uses callback actions,
// with diagonal scaling, and never reads the dense matrix.
void laplace(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root){
    GaussNewton gn{comm,mesh,c,root};
    const eonopt::Vector scale{100.,.5,1.,100.,100.};
    const auto n=scale.size();
    std::size_t calls=0;
    eonopt::Model H=[&](const eonopt::Vector& z){
        auto p=z;for(std::size_t i=0;i<n;++i)p[i]*=scale[i];
        auto g=gn.apply(p,root/("precision-"+std::to_string(++calls)));
        for(std::size_t i=0;i<n;++i)g[i]*=scale[i];
        return g;
    };
    eonopt::Matrix dense(n,eonopt::Vector(n)),L(n,eonopt::Vector(n));
    eonopt::PrecisionOptions o;o.relative_tolerance=1e-8;o.max_iterations=30;o.diagonal.resize(n);
    for(std::size_t j=0;j<n;++j){
        eonopt::Vector e(n);e[j]=1.;auto col=H(e);
        for(std::size_t i=0;i<n;++i)dense[i][j]=col[i];
        o.diagonal[j]=col[j];
    }
    // Independent direct Cholesky in the verification-only five-dimensional
    // coordinate space. Reject asymmetry before using the lower triangle.
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<=i;++j){
        double s=dense[i][j];
        gate(std::abs(s-dense[j][i])<1e-8*std::sqrt(o.diagonal[i]*o.diagonal[j]),"FSI precision symmetry");
        for(std::size_t k=0;k<j;++k)s-=L[i][k]*L[j][k];
        if(i==j){gate(s>0&&std::isfinite(s),"FSI precision positive definiteness");L[i][j]=std::sqrt(s);}
        else L[i][j]=s/L[j][j];
    }
    // Physical scalar functional E_group0 - E_group1, derivative in z.
    const eonopt::Vector g{0.,0.,0.,scale[3],-scale[4]};
    auto y=g;for(std::size_t i=0;i<n;++i){
        for(std::size_t j=0;j<i;++j)y[i]-=L[i][j]*y[j];
        y[i]/=L[i][i];
    }
    const double expected=std::inner_product(y.begin(),y.end(),y.begin(),0.);
    const auto before=calls;
    auto out=eonopt::laplace_variance(H,g,o);
    const double err=std::abs(out.variance-expected)/expected;
    gate(out.solve.converged&&out.solve.actions==calls-before&&expected>0&&err<1e-6,"FSI functional variance vs dense reference");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_LAPLACE_VARIANCE variance=%.17g dense=%.17g relative=%.17g residual=%.17g iterations=%d actions=%d reference_actions=%d PASS\n",
        out.variance,expected,err,out.solve.residual_norm,(int)out.solve.iterations,(int)out.solve.actions,(int)before));
}

// New, distinct refined material-group inverse: noisy odd steps train the
// distributed Newton driver; even steps remain clean independent holdout.
// Native FSI parameter metadata still replicates TWO group coefficients.
void noisy_trust(MPI_Comm comm,const MeshPartition& mesh,Config truth,const fs::path& root){
    Fit fit{comm,mesh,truth,root};fit.train_odd=true;fit.physical_pc=true;fit.relative_noise=2e-5;fit.observations();
    V x;EONSIM_PETSC(VecCreateMPI(comm,PETSC_DECIDE,2,x.put()));
    auto lower=duplicate(x.get()),upper=duplicate(x.get()),g=duplicate(x.get());
    EONSIM_PETSC(VecSet(upper.get(),1.));fill(x.get(),{.48,.42});
    const double initial=fit.evaluate(gather_parameters(x.get()),g.get());
    gate(initial>0,"nonpositive initial noisy FSI objective");
    std::size_t h_calls=0;double max_h_residual=0.;PetscInt max_h_iterations=0;
    eonopt::PetscTrustFG fg=[&](Vec p,PetscReal* f,Vec gradient)->PetscErrorCode{
        try{*f=fit.evaluate(gather_parameters(p),gradient);return 0;}
        catch(const std::exception& e){SETERRQ(comm,PETSC_ERR_LIB,"%s",e.what());}
        catch(...){SETERRQ(comm,PETSC_ERR_LIB,"noisy material FG failed");}
    };
    eonopt::PetscTrustAction hv=[&](Vec p,Vec d,Vec result)->PetscErrorCode{
        try{
            auto z=gather_parameters(p),direction=gather_parameters(d);
            // Solve sensitivity equations at unit input scale. Absolute
            // inner KSP tolerance must not erase small Krylov directions
            // near outer convergence. Rescale the linear action afterward.
            ++h_calls;
            const double magnitude=std::hypot(direction[0],direction[1]);
            gate(std::isfinite(magnitude),"nonfinite material direction");
            if(magnitude==0.){EONSIM_PETSC(VecSet(result,0.));return 0;}
            for(auto& v:direction)v/=magnitude;
            auto c=truth;for(int i=0;i<2;++i)c.fsi.young_groups[i].value=lo+span*z[i];
            GaussNewton gn{comm,mesh,c,root};gn.observation_weight=fit.weight.get();gn.train_odd=true;gn.physical_pc=true;gn.endpoint=0.;gn.prior=0.;
            auto h=gn.apply({0.,0.,0.,span*direction[0],span*direction[1]},root/("newton-hv-"+std::to_string(h_calls)));
            max_h_residual=std::max(max_h_residual,gn.max_linear_residual);max_h_iterations=std::max(max_h_iterations,gn.max_linear_iterations);
            fill(result,{magnitude*span*h[3],magnitude*span*h[4]});return 0;
        }catch(const std::exception& e){SETERRQ(comm,PETSC_ERR_LIB,"%s",e.what());}
        catch(...){SETERRQ(comm,PETSC_ERR_LIB,"noisy material Hessian action failed");}
    };
    // Independent first directional objective check at the initial point:
    // validates new training mask and noisy observation weighting.
    const auto start=gather_parameters(x.get()),gradient=gather_parameters(g.get());
    const std::vector<double> d{.3,-.7};auto plus=start,minus=start;const double eps=1e-4;
    for(int i=0;i<2;++i){plus[i]+=eps*d[i];minus[i]-=eps*d[i];}
    const double fd=(fit.evaluate(plus,nullptr)-fit.evaluate(minus,nullptr))/(2*eps);
    const double slope=std::inner_product(gradient.begin(),gradient.end(),d.begin(),0.);
    const double fd_error=std::abs(fd-slope)/std::max({1e-12,std::abs(fd),std::abs(slope)});
    gate(fd_error<5e-5,"noisy heterogeneous directional gradient");
    eonopt::PetscTrustOptions options;options.initial_radius=.5;options.gradient_tolerance=1e-10;
    options.cg_relative_tolerance=1e-8;options.max_cg_iterations=2;options.max_iterations=30;options.max_evaluations=31;options.max_actions=150;
    eonopt::PetscTrustResult result;
    EONSIM_PETSC(eonopt::distributed_trust_newton(x.get(),lower.get(),upper.get(),fg,hv,&result,options));
    const auto z=gather_parameters(x.get());auto c=truth;
    for(int i=0;i<2;++i)c.fsi.young_groups[i].value=lo+span*z[i];
    double error=0.;for(int i=0;i<2;++i)error=std::max(error,std::abs(c.fsi.young_groups[i].value-truth.fsi.young_groups[i].value)/truth.fsi.young_groups[i].value);
    double numerator=0.,denominator=0.;int held_steps=0;
    solve_fsi_history_recomputed_actions(comm,mesh,c,[&](const FsiStageLinearizationView& v){
        if(v.step%2!=0)return;
        auto target=read(v.stage,root/"observations"/("q-"+std::to_string(v.step)+".vec"));
        auto diff=duplicate(v.stage),weighted=duplicate(v.stage);
        EONSIM_PETSC(VecPointwiseMult(weighted.get(),target.get(),fit.weight.get()));denominator+=dot(target.get(),weighted.get());
        EONSIM_PETSC(VecWAXPY(diff.get(),-1.,target.get(),v.stage));
        EONSIM_PETSC(VecPointwiseMult(weighted.get(),diff.get(),fit.weight.get()));numerator+=dot(diff.get(),weighted.get());++held_steps;
    });
    gate(held_steps==2&&denominator>0&&numerator>=0,"invalid holdout trajectory");
    const double held=std::sqrt(numerator/denominator);
    EONSIM_PETSC(PetscPrintf(comm,"FSI_NOISY_GROUP_TRUST cells=%lld controls=2 E0=%.17g E1=%.17g max_error=%.17g heldout=%.17g gradient_fd=%.17g J0=%.17g J=%.17g KKT=%.17g evaluations=%d H_actions=%d accepted=%d rejected=%d stop=%d\n",
        (long long)mesh.global_cells,c.fsi.young_groups[0].value,c.fsi.young_groups[1].value,error,held,fd_error,initial,result.value,result.projected_gradient,
        (int)result.evaluations,(int)result.actions,(int)result.accepted,(int)result.rejected,(int)result.stop));
    EONSIM_PETSC(PetscPrintf(comm,"FSI_NOISY_GROUP_PHYSICAL_PC max_gradient_residual=%.17g max_hessian_residual=%.17g gradient_max_its=%d hessian_max_its=%d\n",
        fit.max_linear_residual,max_h_residual,(int)fit.max_linear_iterations,(int)max_h_iterations));
    gate(result.stop==eonopt::PetscTrustStop::stationary&&result.actions==static_cast<PetscInt>(h_calls)&&error<.01&&held<.005&&result.value<initial*1e-4,
        "noisy heterogeneous material Newton acceptance");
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
        if(std::string(argv[3])=="noisy-trust"){
            EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free","true"));
            EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc","true"));
            noisy_trust(comm,mesh,c,root);
        }else if(std::string(argv[3])=="hessian"||std::string(argv[3])=="laplace"){
            c.fsi.young_groups[0].value=112.6;c.fsi.young_groups[1].value=153.4;
            EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free","true"));EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc","true"));
            if(std::string(argv[3])=="laplace")laplace(comm,mesh,c,root);
            else hessian(comm,mesh,c,root);
        }else{audit(comm,mesh,c,root);if(!alpha)optimize(comm,mesh,c,root);}
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';status=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())status=1;return status;
}
