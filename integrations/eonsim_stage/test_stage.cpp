#include "eonsim/fsi.hpp"
#include "eonsim/fsi_domains.hpp"
#include "eonopt/petsc_parameter_columns.hpp"
#include "eonopt/petsc_sensitivity.hpp"
#include <filesystem>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <array>

using namespace eonsim;
namespace {
using V=PetscOwner<Vec,VecDestroy>;
using K=PetscOwner<KSP,KSPDestroy>;
void gate(bool pass,const char* what){if(!pass)throw std::runtime_error(what);}
double norm(Vec x){PetscReal n;EONSIM_PETSC(VecNorm(x,NORM_2,&n));return n;}
double inner(Vec x,Vec y){PetscScalar d;EONSIM_PETSC(VecDot(x,y,&d));return d;}
double difference(Vec actual,Vec reference,Vec work){
    EONSIM_PETSC(VecWAXPY(work,-1.,reference,actual));return norm(work)/std::max(1e-12,norm(reference));
}
void direction(Vec x,double frequency){
    PetscInt lo,hi;EONSIM_PETSC(VecGetOwnershipRange(x,&lo,&hi));
    PetscScalar* a;EONSIM_PETSC(VecGetArray(x,&a));
    for(PetscInt i=lo;i<hi;++i)a[i-lo]=std::sin(frequency*(i+1.));
    EONSIM_PETSC(VecRestoreArray(x,&a));
}
FsiStageParameters shift(const FsiStageParameters& p,double h,const std::array<double,3>& d){
    return {p.young+h*d[0],p.solid_density+h*d[1],p.applied_pressure+h*d[2]};
}
double value(Vec state){return .5*inner(state,state);}
void audit(const FsiStageLinearizationView& a,double& slope){
    gate(a.step==1&&a.attempt==1,"expected accepted first stage");
    V d,w,jd,jtw,plus,minus,rp,rm,fd,work,du,lambda,ju,p,jp,g;
    for(auto* v:{&d,&w,&jd,&jtw,&plus,&minus,&rp,&rm,&fd,&work,&du,&lambda,&ju})
        EONSIM_PETSC(VecDuplicate(a.stage,v->put()));
    direction(d.get(),.37);direction(w.get(),.23);
    EONSIM_PETSC(MatMult(a.tangent,d.get(),jd.get()));EONSIM_PETSC(MatMultTranspose(a.tangent,w.get(),jtw.get()));
    double trans=std::abs(inner(w.get(),jd.get())-inner(jtw.get(),d.get()))/std::max(1.,std::abs(inner(w.get(),jd.get())));
    gate(trans<1e-11,"global projected tangent transpose dot identity");
    constexpr double h=1e-7;
    EONSIM_PETSC(VecWAXPY(plus.get(),h,d.get(),a.stage));EONSIM_PETSC(VecWAXPY(minus.get(),-h,d.get(),a.stage));
    a.evaluate_residual(plus.get(),a.parameters,rp.get());a.evaluate_residual(minus.get(),a.parameters,rm.get());
    EONSIM_PETSC(VecWAXPY(fd.get(),-1.,rm.get(),rp.get()));EONSIM_PETSC(VecScale(fd.get(),.5/h));
    double state_error=difference(jd.get(),fd.get(),work.get());gate(state_error<5e-7,"global exact tangent versus frozen residual FD");
    a.evaluate_residual(a.stage,a.parameters,rp.get());
    EONSIM_PETSC(VecWAXPY(work.get(),-1.,a.residual,rp.get()));gate(norm(work.get())<1e-12,"frozen residual reproduction");
    gate(norm(a.residual)<1e-7,"observer stage is not converged");
    // Independent finite differences of the actual stage residual, separately
    // for every physical parameter (not a finite difference of the columns).
    double max_error=0;
    for(int i=0;i<3;++i){
        std::array<double,3> e{};e[i]=1.;const double eps=i==0?1e-3:1e-5;
        a.evaluate_residual(a.stage,shift(a.parameters,eps,e),rp.get());a.evaluate_residual(a.stage,shift(a.parameters,-eps,e),rm.get());
        EONSIM_PETSC(VecWAXPY(fd.get(),-1.,rm.get(),rp.get()));EONSIM_PETSC(VecScale(fd.get(),.5/eps));
        gate(norm(a.parameter_columns[i])>1e-10,"unobservable parameter column");
        max_error=std::max(max_error,difference(a.parameter_columns[i],fd.get(),work.get()));
    }
    gate(max_error<2e-6,"projected parameter column FD");
    MPI_Comm comm=PetscObjectComm((PetscObject)a.stage);
    EONSIM_PETSC(VecCreateMPI(comm,PETSC_DECIDE,3,p.put()));EONSIM_PETSC(VecDuplicate(p.get(),jp.put()));EONSIM_PETSC(VecDuplicate(p.get(),g.put()));
    const std::array<double,3> dp{8.,.13,.07};
    PetscInt lo,hi;PetscScalar* arr;EONSIM_PETSC(VecGetOwnershipRange(p.get(),&lo,&hi));EONSIM_PETSC(VecGetArray(p.get(),&arr));
    for(PetscInt i=lo;i<hi;++i)arr[i-lo]=dp[i];EONSIM_PETSC(VecRestoreArray(p.get(),&arr));
    EONSIM_PETSC(VecSet(jp.get(),0.));EONSIM_PETSC(VecCopy(a.stage,ju.get()));
    eonopt::PetscParameterColumns columns;
    EONSIM_PETSC(columns.initialize(p.get(),std::vector<Vec>(a.parameter_columns.begin(),a.parameter_columns.end())));
    EONSIM_PETSC(MatMult(columns.get(),p.get(),rp.get()));EONSIM_PETSC(MatMultTranspose(columns.get(),w.get(),g.get()));
    double param_dot=std::abs(inner(w.get(),rp.get())-inner(p.get(),g.get()))/std::max(1.,std::abs(inner(w.get(),rp.get())));
    gate(param_dot<1e-12,"rectangular parameter operator transpose");
    K k;EONSIM_PETSC(KSPCreate(comm,k.put()));EONSIM_PETSC(KSPSetOperators(k.get(),a.tangent,a.tangent));
    EONSIM_PETSC(KSPSetType(k.get(),KSPPREONLY));PC pc;EONSIM_PETSC(KSPGetPC(k.get(),&pc));EONSIM_PETSC(PCSetType(pc,PCLU));
    EONSIM_PETSC(PCFactorSetMatSolverType(pc,MATSOLVERMUMPS));
    EONSIM_PETSC(KSPSetErrorIfNotConverged(k.get(),PETSC_TRUE));
    EONSIM_PETSC(eonopt::petsc_tangent_direction(k.get(),columns.get(),p.get(),rp.get(),du.get()));
    EONSIM_PETSC(eonopt::petsc_adjoint_gradient(k.get(),columns.get(),ju.get(),jp.get(),lambda.get(),g.get()));
    slope=inner(g.get(),p.get());const double ts=inner(ju.get(),du.get());
    gate(std::abs(slope-ts)<1e-8*std::max(1.,std::abs(ts)),"actual FSI tangent and adjoint slope differ");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_STAGE_AUDIT dofs=%lld state_fd=%.17g parameter_fd=%.17g transpose=%.17g parameter_transpose=%.17g tangent=%.17g adjoint=%.17g\n",
        (long long)a.layout.global,state_error,max_error,trans,param_dot,ts,slope));
}
void verify(const std::filesystem::path& path,const std::filesystem::path& work){
    MPI_Comm comm=PETSC_COMM_WORLD;int rank,size;MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&size);
    auto config=read_config(path);
    config.fsi.steps=1;config.fsi.young=121.3;config.fsi.solid_density=1.07;config.fsi.pressure=.91;config.fsi.dt=.017;
    config.fsi.output_interval=0;config.output=work/"unused.vtu";
    config.solver.relative_tolerance=1e-11;config.solver.absolute_tolerance=1e-12;
    if(rank==0)std::filesystem::create_directories(work);
    MPI_Barrier(comm);
    MeshPartition mesh;
    if(size==1)mesh=read_fsi_domains(config.mesh,config.fsi.domains);
    else{
        if(rank==0){auto global=read_fsi_domains(config.mesh,config.fsi.domains);prepare_partitions(global,size,work/"partition");}
        MPI_Barrier(comm);mesh=read_partition(work/"partition",rank,size);
    }
    double adj=0,base=0;int calls=0;
    solve_fsi_linearized(comm,mesh,config,[&](const FsiStageLinearizationView& a){++calls;base=value(a.stage);audit(a,adj);});
    gate(calls==1&&base>0,"observer call count");
    // Full independent nonlinear re-solves from parameter-independent zero
    // initial history. No derivative columns or tangent solves used to obtain J.
    const std::array<double,3> dir{8.,.13,.07};
    auto objective=[&](double h){
        auto c=config;c.fsi.young+=h*dir[0];c.fsi.solid_density+=h*dir[1];c.fsi.pressure+=h*dir[2];
        double val=0;int seen=0;solve_fsi_linearized(comm,mesh,c,[&](const FsiStageLinearizationView& a){val=value(a.stage);++seen;});
        gate(seen==1,"perturbed step count");return val;
    };
    const double eps=2e-4,fd=(objective(eps)-objective(-eps))/(2*eps);
    double error=std::abs(fd-adj)/std::max(1e-10,std::abs(fd));
    gate(error<2e-5,"whole first-step FSI objective gradient FD");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_FIRST_STEP_GRADIENT ranks=%d objective=%.17g adjoint=%.17g full_solve_fd=%.17g relative_error=%.17g PASS\n",size,base,adj,fd,error));
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;
    int status=0;
    try{gate(argc>=3,"case and work directory required");verify(argv[1],argv[2]);}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';status=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())status=1;return status;
}
