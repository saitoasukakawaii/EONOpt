#pragma once
#include <eonsim/fsi.hpp>
#include <eonsim/fsi_domains.hpp>
#include <eonopt/native_replay.hpp>
#include <eonopt/petsc_implicit_history.hpp>
#include <eonopt/petsc_coupled_sweep_pc.hpp>
#include <petscviewer.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <functional>
#include <array>
#include <chrono>
#if defined(__linux__)
#include <sys/resource.h>
#endif

namespace action_fixture {
using namespace eonsim;
namespace fs=std::filesystem;
using V=PetscOwner<Vec,VecDestroy>;
using K=PetscOwner<KSP,KSPDestroy>;
using Viewer=PetscOwner<PetscViewer,PetscViewerDestroy>;
inline void gate(bool condition,const char* reason){if(!condition)throw std::runtime_error(reason);}
inline V duplicate(Vec v,bool copy=false){V a;EONSIM_PETSC(VecDuplicate(v,a.put()));if(copy)EONSIM_PETSC(VecCopy(v,a.get()));else EONSIM_PETSC(VecSet(a.get(),0));return a;}
inline double dot(Vec x,Vec y){PetscScalar v;EONSIM_PETSC(VecDot(x,y,&v));return v;}
inline double norm(Vec x){PetscReal v;EONSIM_PETSC(VecNorm(x,NORM_2,&v));return v;}
inline double relative(Vec a,Vec b){auto d=duplicate(a);EONSIM_PETSC(VecWAXPY(d.get(),-1.,b,a));return norm(d.get())/std::max(1e-12,norm(b));}
inline void direction(Vec v,double w){PetscInt lo,hi;PetscScalar* x;EONSIM_PETSC(VecGetOwnershipRange(v,&lo,&hi));EONSIM_PETSC(VecGetArray(v,&x));
    for(PetscInt i=lo;i<hi;++i)x[i-lo]=std::sin(w*(i+1.));EONSIM_PETSC(VecRestoreArray(v,&x));}
inline void fill(Vec v,const std::vector<double>& values){PetscInt lo,hi;PetscScalar* x;EONSIM_PETSC(VecGetOwnershipRange(v,&lo,&hi));EONSIM_PETSC(VecGetArray(v,&x));
    for(PetscInt i=lo;i<hi;++i)x[i-lo]=values.at(i);EONSIM_PETSC(VecRestoreArray(v,&x));}
inline std::vector<double> gather_parameters(Vec x){
    PetscInt n;EONSIM_PETSC(VecGetSize(x,&n));gate(n<=1024,"only small parameter vectors may be gathered");
    PetscOwner<VecScatter,VecScatterDestroy> scatter;V all;EONSIM_PETSC(VecScatterCreateToAll(x,scatter.put(),all.put()));
    EONSIM_PETSC(VecScatterBegin(scatter.get(),x,all.get(),INSERT_VALUES,SCATTER_FORWARD));EONSIM_PETSC(VecScatterEnd(scatter.get(),x,all.get(),INSERT_VALUES,SCATTER_FORWARD));
    const PetscScalar* a;EONSIM_PETSC(VecGetArrayRead(all.get(),&a));std::vector<double> out(a,a+n);EONSIM_PETSC(VecRestoreArrayRead(all.get(),&a));return out;
}
inline void fresh_directory(MPI_Comm comm,const fs::path& path){
    int rank,ok=1;MPI_Comm_rank(comm,&rank);
    if(rank==0){try{ok=fs::create_directories(path)?1:0;}catch(...){ok=0;}}
    MPI_Bcast(&ok,1,MPI_INT,0,comm);gate(ok,"experiment directory must be new");
}
inline void save(Vec v,const fs::path& file){Viewer out;auto comm=PetscObjectComm((PetscObject)v);
    EONSIM_PETSC(PetscViewerBinaryOpen(comm,file.string().c_str(),FILE_MODE_WRITE,out.put()));EONSIM_PETSC(PetscViewerBinarySetSkipInfo(out.get(),PETSC_TRUE));EONSIM_PETSC(VecView(v,out.get()));}
inline V read(Vec layout,const fs::path& file){auto v=duplicate(layout);Viewer in;auto comm=PetscObjectComm((PetscObject)layout);
    EONSIM_PETSC(PetscViewerBinaryOpen(comm,file.string().c_str(),FILE_MODE_READ,in.put()));EONSIM_PETSC(PetscViewerBinarySetSkipInfo(in.get(),PETSC_TRUE));EONSIM_PETSC(VecLoad(v.get(),in.get()));return v;}
inline fs::path generation(const fs::path& dir,int step){
    fs::path found;for(const auto& entry:fs::directory_iterator(dir))if(entry.is_directory()&&fs::exists(entry.path()/"manifest")){
        std::ifstream in(entry.path()/"manifest");std::string format;int ranks=0,k=-1;in>>format>>ranks>>k;
        if(in&&format=="EONSim_checkpoint_v3"&&k==step){gate(found.empty(),"duplicate checkpoint generation");found=entry.path();}}
    gate(!found.empty(),"missing native checkpoint");return found;
}
// Optional owner lives longer than the returned KSP; default path unchanged.
inline K solver(const FsiStageLinearizationView& v,eonopt::PetscCoupledSweepPC* physics=nullptr){
    gate(v.state_action&&v.state_preconditioner&&!v.tangent&&v.history&&v.history->local_actions,"expected local action mode");
    K k;auto comm=PetscObjectComm((PetscObject)v.stage);EONSIM_PETSC(KSPCreate(comm,k.put()));
    EONSIM_PETSC(KSPSetOperators(k.get(),v.state_action,v.state_preconditioner));EONSIM_PETSC(KSPSetType(k.get(),KSPGMRES));
    EONSIM_PETSC(KSPSetPCSide(k.get(),PC_RIGHT));EONSIM_PETSC(KSPSetNormType(k.get(),KSP_NORM_UNPRECONDITIONED));EONSIM_PETSC(KSPGMRESSetRestart(k.get(),60));
    PC pc;EONSIM_PETSC(KSPGetPC(k.get(),&pc));
    if(physics){
        auto fluid=v.layout.fields.at("velocity");const auto& pressure=v.layout.fields.at("pressure");
        fluid.insert(fluid.end(),pressure.begin(),pressure.end());
        std::vector<std::vector<PetscInt>> groups{v.layout.fields.at("structure"),fluid,v.layout.fields.at("mesh")};
        for(auto& group:groups)std::sort(group.begin(),group.end());
        EONSIM_PETSC(physics->initialize(v.state_preconditioner,groups,{0,2}));
        EONSIM_PETSC(physics->attach(pc));EONSIM_PETSC(KSPGMRESSetRestart(k.get(),100));
    }else{EONSIM_PETSC(PCSetType(pc,PCLU));EONSIM_PETSC(PCFactorSetMatSolverType(pc,MATSOLVERMUMPS));}
    EONSIM_PETSC(KSPSetTolerances(k.get(),1e-11,1e-12,PETSC_DEFAULT,physics?700:300));EONSIM_PETSC(KSPSetErrorIfNotConverged(k.get(),PETSC_TRUE));return k;
}
inline eonopt::PetscImplicitTransition ops(const FsiStageLinearizationView& v,KSP k){
    const auto& h=*v.history;return {k,h.residual_history,h.residual_parameters,h.endpoint_stage,h.endpoint_history,h.endpoint_parameters};
}
inline void shell_gate(const FsiStageLinearizationView& v){
    gate(v.history&&v.history->local_actions&&v.tangent==nullptr&&v.state_preconditioner&&v.state_action,"no assembled exact state/history matrices allowed");
    const auto& h=*v.history;
    for(Mat m:{v.state_action,h.residual_history,h.residual_parameters,h.endpoint_stage,h.endpoint_history,h.endpoint_parameters}){
        PetscBool yes=PETSC_FALSE;EONSIM_PETSC(PetscObjectTypeCompare((PetscObject)m,MATSHELL,&yes));gate(yes,"expected history MatShell");}
}
using Objective=std::function<double(const FsiStageLinearizationView&,Vec,Vec)>;
// Audit-only snapshots are disk-backed full stage and H vectors, not an
// in-memory derivative tape. All derivative shells and PC objects expire
// with their callbacks. The native checkpoint stride controls restart work.
struct Result {
    double value=0,tangent=0,forward_seconds=0,reverse_seconds=0,max_replay_error=0;
    std::size_t steps=0,recomputed=0;
    unsigned long long max_plan_entries=0,max_plan_bytes=0;
    eonopt::PetscTransitionSolveAudit linear;
    V gradient;
};
inline Result run(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root,
        std::size_t stride,const Objective& cost,const std::vector<double>& dp,bool gradient,bool tangent=false,
        const std::function<void(const FsiStageLinearizationView&)>& audit={},bool regenerate=false,bool physical_pc=false,
        const std::vector<OwnedYoungCell>* owned_field=nullptr,Vec distributed_direction=nullptr){
    gate(!owned_field||(!tangent||distributed_direction),"owned material tangent requires distributed direction");
    gate(!distributed_direction||owned_field,"distributed direction requires owned material field");
    fresh_directory(comm,root);
    Result r;V prior,direction_p,carry;
    c.checkpoint=gradient?root/"native":fs::path{};c.fsi.checkpoint_interval=static_cast<int>(stride);
    const auto start=std::chrono::steady_clock::now();
    std::vector<std::int64_t> ids;
    if(owned_field)for(const auto& cell:mesh.cells)if(cell.physical_tag==c.fsi.domains.solid_region)ids.push_back(cell.global_id);
    auto check_parameter_layout=[&](const FsiStageLinearizationView& v){
        gate(v.history->owned_young_parameters==(owned_field!=nullptr),"unexpected parameter mode");
        if(owned_field)gate(v.history->local_parameter_cell_ids==ids&&v.history->parameter_names.empty(),"owned material parameter ordering changed");
    };
    const auto solve=[&](MPI_Comm m,const MeshPartition& partition,const Config& conf,const FsiStageObserver& observer,PetscInt cap){
        if(owned_field)return solve_fsi_owned_young_history_actions(m,partition,conf,*owned_field,observer,regenerate,cap);
        return (regenerate?solve_fsi_history_recomputed_actions:solve_fsi_history_actions)(m,partition,conf,observer,cap);
    };
    solve(comm,mesh,c,[&](const FsiStageLinearizationView& v){
        shell_gate(v);check_parameter_layout(v);gate(v.history->regenerated_actions==regenerate&&(!regenerate||v.history->local_entries==0),"unexpected history storage backend");gate(v.step==static_cast<int>(r.steps+1)&&v.attempt==1,"changed accepted step schedule");
        ++r.steps;r.value+=cost(v,nullptr,nullptr);
        if(audit)audit(v);
        unsigned long long entries=v.history->local_entries,bytes=v.history->local_plan_bytes,total[2]{},local[2]{entries,bytes};
        MPI_Allreduce(local,total,2,MPI_UNSIGNED_LONG_LONG,MPI_SUM,comm);
        r.max_plan_entries=std::max(r.max_plan_entries,total[0]);r.max_plan_bytes=std::max(r.max_plan_bytes,total[1]);
        if(gradient){
            save(v.stage,root/("q-"+std::to_string(v.step)+".vec"));save(v.history->after,root/("h-"+std::to_string(v.step)+".vec"));
            if(!r.gradient.get()){
                EONSIM_PETSC(MatCreateVecs(v.history->residual_parameters,r.gradient.put(),nullptr));EONSIM_PETSC(VecSet(r.gradient.get(),0));
                carry=duplicate(v.history->after);prior=duplicate(v.history->before);
                direction_p=duplicate(r.gradient.get());
                if(owned_field){
                    if(distributed_direction){
                        PetscInt n,lo,hi,m,l,h;
                        EONSIM_PETSC(VecGetSize(direction_p.get(),&n));EONSIM_PETSC(VecGetOwnershipRange(direction_p.get(),&lo,&hi));
                        EONSIM_PETSC(VecGetSize(distributed_direction,&m));EONSIM_PETSC(VecGetOwnershipRange(distributed_direction,&l,&h));
                        gate(n==m&&lo==l&&hi==h,"distributed material direction layout");
                        EONSIM_PETSC(VecCopy(distributed_direction,direction_p.get()));
                    }
                }else fill(direction_p.get(),dp);
            }
            if(tangent){
                auto dq=duplicate(v.stage),next=duplicate(v.history->after),jq=duplicate(v.stage),jh=duplicate(v.history->after);
                eonopt::PetscCoupledSweepPC physics;auto k=solver(v,physical_pc?&physics:nullptr);EONSIM_PETSC(eonopt::implicit_transition_tangent(ops(v,k.get()),prior.get(),direction_p.get(),dq.get(),next.get(),&r.linear));
                cost(v,jq.get(),jh.get());r.tangent+=dot(jq.get(),dq.get())+dot(jh.get(),next.get());prior=std::move(next);
            }
        }
    },20000);
    r.forward_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    gate(r.steps>0&&std::isfinite(r.value),"empty/nonfinite FSI objective");
    if(!gradient)return r;
    prior=V{};direction_p=V{};
    eonopt::NativeReplayPlan plan(r.steps,stride);
    const auto reverse_start=std::chrono::steady_clock::now();
    for(std::size_t i=0;i<plan.steps();++i){
        auto task=plan.task(i);Config variant=c;variant.checkpoint.clear();variant.stop_after=static_cast<int>(task.target_step);
        variant.restart=task.checkpoint_step?generation(c.checkpoint,static_cast<int>(task.checkpoint_step)):fs::path{};
        std::size_t seen=task.checkpoint_step;bool consumed=false;
        solve(comm,mesh,variant,[&](const FsiStageLinearizationView& v){
            shell_gate(v);check_parameter_layout(v);gate(v.history->regenerated_actions==regenerate&&(!regenerate||v.history->local_entries==0),"unexpected replay storage backend");gate(static_cast<std::size_t>(v.step)==++seen&&seen<=task.target_step&&v.attempt==1,"native replay schedule mismatch");
            ++r.recomputed;
            auto q=read(v.stage,root/("q-"+std::to_string(v.step)+".vec")),h=read(v.history->after,root/("h-"+std::to_string(v.step)+".vec"));
            double error=std::max(relative(v.stage,q.get()),relative(v.history->after,h.get()));
            gate(error<1e-8,"replayed stage or endpoint differs from forward disk snapshot");r.max_replay_error=std::max(r.max_replay_error,error);
            if(seen==task.target_step){
                auto jq=duplicate(v.stage),jh=duplicate(v.history->after),jp=duplicate(r.gradient.get()),old=duplicate(carry.get());
                cost(v,jq.get(),jh.get());eonopt::PetscCoupledSweepPC physics;auto k=solver(v,physical_pc?&physics:nullptr);
                EONSIM_PETSC(eonopt::implicit_transition_reverse(ops(v,k.get()),jq.get(),jh.get(),jp.get(),carry.get(),old.get(),r.gradient.get(),&r.linear));
                carry=std::move(old);consumed=true;
            }
        },20000);
        gate(consumed&&seen==task.target_step,"reverse target not consumed");
    }
    r.reverse_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-reverse_start).count();
    gate(r.recomputed==plan.recomputed_steps()&&r.linear.transpose_solves==static_cast<PetscInt>(r.steps),"reverse recomputation accounting");
    return r;
}
// Linux getrusage is the process lifetime high-water mark, not a synchronized
// total memory peak. The max over ranks is useful for per-task allocation.
inline void report_rank_peak_rss(MPI_Comm comm){
#if defined(__linux__)
    struct rusage usage{};int ok=getrusage(RUSAGE_SELF,&usage)==0&&usage.ru_maxrss>=0,all=0;
    MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,comm);gate(all,"getrusage failed");
    unsigned long long local=static_cast<unsigned long long>(usage.ru_maxrss)*1024ULL,max=0,sum=0;
    MPI_Allreduce(&local,&max,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,comm);
    MPI_Allreduce(&local,&sum,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,comm);
    EONSIM_PETSC(PetscPrintf(comm,"FSI_RSS max_rank_peak_bytes=%llu sum_rank_individual_peak_bytes=%llu source=getrusage_linux\n",max,sum));
#else
    EONSIM_PETSC(PetscPrintf(comm,"FSI_RSS unavailable=1\n"));
#endif
}
inline Config fixture_config(const fs::path& case_path,const fs::path& output){
    auto c=read_config(case_path);c.fsi.steps=6;c.fsi.dt=.014;c.fsi.young=126.2;c.fsi.solid_density=1.14;c.fsi.pressure=.87;c.fsi.pressure_time.reset();
    c.fsi.output_interval=0;c.output=output;c.time_control.max_retries=0;c.time_control.step_sizes.clear();c.time_control.events.clear();
    c.solver.relative_tolerance=1e-11;c.solver.absolute_tolerance=1e-12;
    return c;
}
inline MeshPartition partition(MPI_Comm comm,const Config& c,const fs::path& root){
    int rank,size;MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&size);
    if(size==1)return read_fsi_domains(c.mesh,c.fsi.domains);
    if(rank==0){auto global=read_fsi_domains(c.mesh,c.fsi.domains);prepare_partitions(global,size,root/"partition");}
    MPI_Barrier(comm);return read_partition(root/"partition",rank,size);
}
}
