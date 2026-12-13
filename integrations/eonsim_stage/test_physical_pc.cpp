#include "action_fixture.hpp"
#include <eonopt/petsc_fixed_galerkin.hpp>
#include <eonopt/petsc_coupled_sweep_pc.hpp>
using namespace action_fixture;
namespace {
using M=PetscOwner<Mat,MatDestroy>;
using I=PetscOwner<IS,ISDestroy>;
struct Audit {double dot=0,forward=0,transpose=0,residual=0;PetscInt iterations=0;};
Audit verify(KSP k,Mat a,Vec layout){
    auto x=duplicate(layout),y=duplicate(layout),bx=duplicate(layout),bty=duplicate(layout),rhs=duplicate(layout),solution=duplicate(layout);
    direction(x.get(),.11);direction(y.get(),.19);PC pc;EONSIM_PETSC(KSPGetPC(k,&pc));
    EONSIM_PETSC(PCApply(pc,x.get(),bx.get()));EONSIM_PETSC(PCApplyTranspose(pc,y.get(),bty.get()));
    Audit out;out.dot=std::abs(dot(y.get(),bx.get())-dot(x.get(),bty.get()))/std::max({1e-12,norm(y.get())*norm(bx.get()),norm(x.get())*norm(bty.get())});
    gate(out.dot<1e-11,"physical PC transpose dot identity");
    eonopt::PetscTransitionSolveAudit audit;
    EONSIM_PETSC(MatMult(a,x.get(),rhs.get()));EONSIM_PETSC(eonopt::implicit_detail::solve(k,rhs.get(),solution.get(),false,&audit));
    out.forward=relative(solution.get(),x.get());
    EONSIM_PETSC(MatMultTranspose(a,y.get(),rhs.get()));EONSIM_PETSC(eonopt::implicit_detail::solve(k,rhs.get(),solution.get(),true,&audit));
    out.transpose=relative(solution.get(),y.get());out.residual=audit.max_relative_residual;out.iterations=audit.max_iterations;
    gate(out.forward<2e-5&&out.transpose<2e-5,"physical PC manufactured state error");return out;
}
K krylov(Mat a,Mat p){
    K k;auto comm=PetscObjectComm((PetscObject)a);EONSIM_PETSC(KSPCreate(comm,k.put()));EONSIM_PETSC(KSPSetOperators(k.get(),a,p));
    EONSIM_PETSC(KSPSetType(k.get(),KSPGMRES));EONSIM_PETSC(KSPSetPCSide(k.get(),PC_RIGHT));EONSIM_PETSC(KSPSetNormType(k.get(),KSP_NORM_UNPRECONDITIONED));
    EONSIM_PETSC(KSPGMRESSetRestart(k.get(),100));EONSIM_PETSC(KSPSetTolerances(k.get(),1e-10,1e-12,PETSC_DEFAULT,700));EONSIM_PETSC(KSPSetErrorIfNotConverged(k.get(),PETSC_TRUE));return k;
}
void subblock(const FsiStageLinearizationView& v,const char* field){
    MPI_Comm comm=PetscObjectComm((PetscObject)v.stage);auto rows=v.layout.fields.at(field);std::sort(rows.begin(),rows.end());
    I is;M a;EONSIM_PETSC(ISCreateGeneral(comm,static_cast<PetscInt>(rows.size()),rows.data(),PETSC_COPY_VALUES,is.put()));
    EONSIM_PETSC(MatCreateSubMatrix(v.state_preconditioner,is.get(),is.get(),MAT_INITIAL_MATRIX,a.put()));
    eonopt::PetscFixedGalerkin mg;EONSIM_PETSC(mg.initialize(a.get(),12));
    auto k=krylov(a.get(),a.get());PC pc;EONSIM_PETSC(KSPGetPC(k.get(),&pc));EONSIM_PETSC(mg.attach(pc));EONSIM_PETSC(KSPSetUp(k.get()));
    V x;EONSIM_PETSC(MatCreateVecs(a.get(),x.put(),nullptr));auto q=verify(k.get(),a.get(),x.get());PetscInt n;EONSIM_PETSC(VecGetSize(x.get(),&n));
    EONSIM_PETSC(PetscPrintf(comm,"FSI_PHYSICAL_AMG field=%s dofs=%lld levels=%d transpose_dot=%.17g forward_error=%.17g transpose_error=%.17g iterations=%d true_residual=%.17g PASS\n",
        field,(long long)n,(int)mg.levels(),q.dot,q.forward,q.transpose,(int)q.iterations,q.residual));
}
void coupled(const FsiStageLinearizationView& v,bool multigrid){
    auto fluid=v.layout.fields.at("velocity");const auto& pressure=v.layout.fields.at("pressure");
    fluid.insert(fluid.end(),pressure.begin(),pressure.end());
    std::vector<std::vector<PetscInt>> groups{v.layout.fields.at("structure"),fluid,v.layout.fields.at("mesh")};
    for(auto& g:groups)std::sort(g.begin(),g.end());
    eonopt::PetscCoupledSweepPC pc_owner;
    EONSIM_PETSC(pc_owner.initialize(v.state_preconditioner,groups,multigrid?std::vector<int>{0,2}:std::vector<int>{}));
    auto k=krylov(v.state_action,v.state_preconditioner);PC pc;EONSIM_PETSC(KSPGetPC(k.get(),&pc));EONSIM_PETSC(pc_owner.attach(pc));EONSIM_PETSC(KSPSetUp(k.get()));
    auto q=verify(k.get(),v.state_action,v.stage);
    EONSIM_PETSC(PetscPrintf(PetscObjectComm((PetscObject)v.stage),"FSI_COUPLED_SWEEP amg=%d transpose_dot=%.17g forward_error=%.17g transpose_error=%.17g iterations=%d true_residual=%.17g PASS\n",
        (int)multigrid,q.dot,q.forward,q.transpose,(int)q.iterations,q.residual));
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=0;
    try{
        gate(argc>=3,"case and fresh work directory required");auto comm=PETSC_COMM_WORLD;fs::path root=argv[2];fresh_directory(comm,root);
        auto c=fixture_config(argv[1],root/"unused.vtu");c.fsi.steps=2;c.fsi.young=108.3;c.fsi.mesh_elasticity_poisson=.3;c.fsi.solid_density=.35;
        c.time_integration.scheme=TimeScheme::generalized_alpha;c.time_integration.rho_infinity=.5;c.fsi.regular_tet_stabilization=true;c.fsi.stabilization_tau.reset();
        EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free","true"));EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc","true"));
        auto mesh=partition(comm,c,root);
        solve_fsi_history_recomputed_actions(comm,mesh,c,[&](const FsiStageLinearizationView& v){
            shell_gate(v);if(v.step!=2)return;
            subblock(v,"structure");subblock(v,"mesh");coupled(v,false);coupled(v,true);
        });
        report_rank_peak_rss(comm);
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';rc=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
