#include "eonopt/distributed_checkpoint.hpp"
#include "eonopt/checkpoint_plan.hpp"
#include "eonopt/petsc_implicit_history.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>
namespace eonopt {
namespace {
namespace fs=std::filesystem;
struct VecOwner {
    Vec v=nullptr;
    VecOwner()=default;VecOwner(const VecOwner&)=delete;VecOwner& operator=(const VecOwner&)=delete;
    VecOwner(VecOwner&& x)noexcept:v(x.v){x.v=nullptr;}
    ~VecOwner(){if(v)VecDestroy(&v);}
};
struct Viewer { PetscViewer v=nullptr;~Viewer(){if(v)PetscViewerDestroy(&v);} };
template<class F> PetscErrorCode root_check(MPI_Comm comm,F f,const char* message) {
    PetscFunctionBeginUser;
    PetscMPIInt rank;PetscCallMPI(MPI_Comm_rank(comm,&rank));int ok=1;
    if(rank==0){try{ok=f()?1:0;}catch(...){ok=0;}}
    PetscCallMPI(MPI_Bcast(&ok,1,MPI_INT,0,comm));
    PetscCheck(ok,comm,PETSC_ERR_FILE_UNEXPECTED,"%s",message);
    PetscFunctionReturn(0);
}
std::string checksum(const fs::path& path){
    std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("checkpoint open");
    std::uint64_t hash=14695981039346656037ULL;char data[8192];
    while(in.read(data,sizeof(data))||in.gcount()){
        for(std::streamsize k=0;k<in.gcount();++k){hash^=static_cast<unsigned char>(data[k]);hash*=1099511628211ULL;}
    }
    if(!in.eof()||in.bad())throw std::runtime_error("checkpoint read");
    std::ostringstream s;s<<std::hex<<std::setw(16)<<std::setfill('0')<<hash;return s.str();
}
bool write_text(const fs::path& path,const std::string& data){
    auto tmp=path;tmp+=".tmp";
    std::ofstream out(tmp,std::ios::binary);out<<data;out.close();if(!out)return false;
    fs::rename(tmp,path);return true;
}
std::string read_text(const fs::path& path){
    std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("checkpoint metadata open");
    std::ostringstream s;s<<in.rdbuf();if(in.bad())throw std::runtime_error("checkpoint metadata read");return s.str();
}
std::vector<PetscInt> schedule(PetscInt steps,PetscInt stride){
    std::vector<PetscInt> s{0};for(PetscInt k=0;k<steps;){k+=std::min(stride,steps-k);s.push_back(k);}return s;
}
std::string manifest(const std::string& identity,PetscInt steps,PetscInt stride,PetscInt size) {
    return "EONOPT-PETSC-CHECKPOINT-1\n"+std::to_string(size)+" "+std::to_string(steps)+" "+std::to_string(stride)+"\n"+identity+"\n";
}
fs::path file(const fs::path& directory,PetscInt step){return directory/("step-"+std::to_string(step)+".vec");}
PetscErrorCode finite_vector(Vec v) {
    PetscFunctionBeginUser;PetscReal n;PetscCall(VecNorm(v,NORM_INFINITY,&n));
    PetscCheck(std::isfinite(n),PetscObjectComm((PetscObject)v),PETSC_ERR_FP,"Nonfinite distributed state or derivative");PetscFunctionReturn(0);
}
PetscErrorCode store(const fs::path& directory,PetscInt step,Vec v){
    PetscFunctionBeginUser;MPI_Comm comm=PetscObjectComm((PetscObject)v);
    const auto p=file(directory,step);auto temp=p;temp+=".part";
    PetscCall(finite_vector(v));
    {Viewer out;PetscCall(PetscViewerBinaryOpen(comm,temp.string().c_str(),FILE_MODE_WRITE,&out.v));
     PetscCall(PetscViewerBinarySetSkipInfo(out.v,PETSC_TRUE));PetscCall(VecView(v,out.v));PetscCall(PetscViewerDestroy(&out.v));}
    PetscCall(root_check(comm,[&]{if(fs::exists(p))return false;fs::rename(temp,p);auto tag=p;tag+=".fnv64";return write_text(tag,checksum(p)+"\n");},"Failed to publish checkpoint"));
    PetscFunctionReturn(0);
}
PetscErrorCode restore(const fs::path& directory,PetscInt step,Vec v){
    PetscFunctionBeginUser;MPI_Comm comm=PetscObjectComm((PetscObject)v);const auto p=file(directory,step);
    PetscCall(root_check(comm,[&]{auto tag=p;tag+=".fnv64";return read_text(tag)==checksum(p)+"\n";},"Checkpoint missing or checksum mismatch"));
    Viewer in;PetscCall(PetscViewerBinaryOpen(comm,p.string().c_str(),FILE_MODE_READ,&in.v));PetscCall(PetscViewerBinarySetSkipInfo(in.v,PETSC_TRUE));PetscCall(VecLoad(v,in.v));PetscCall(PetscViewerDestroy(&in.v));
    PetscCall(finite_vector(v));PetscFunctionReturn(0);
}
PetscErrorCode arguments(Vec v,const std::string& id,PetscInt steps,PetscInt stride) {
    PetscFunctionBeginUser;PetscCheck(v,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing state layout");
    PetscCheck(!id.empty()&&id.find_first_of("\r\n")==std::string::npos&&steps>0&&steps<std::numeric_limits<PetscInt>::max()&&stride>0,PetscObjectComm((PetscObject)v),PETSC_ERR_ARG_WRONG,"Invalid checkpoint identity or schedule");
    PetscFunctionReturn(0);
}
}
PetscErrorCode record_distributed_checkpoints(const fs::path& dir,const std::string& id,Vec initial,PetscInt steps,PetscInt stride,DistributedAdvance advance,void* ctx){
    PetscFunctionBeginUser;PetscCall(arguments(initial,id,steps,stride));MPI_Comm comm=PetscObjectComm((PetscObject)initial);
    PetscCheck(advance,comm,PETSC_ERR_ARG_NULL,"Missing advance callback");
    PetscCall(root_check(comm,[&]{return fs::create_directory(dir);},"Checkpoint directory must be new and parent must exist"));
    VecOwner cur,next;PetscCall(VecDuplicate(initial,&cur.v));PetscCall(VecDuplicate(initial,&next.v));PetscCall(VecCopy(initial,cur.v));PetscCall(store(dir,0,cur.v));
    for(PetscInt k=1;k<=steps;++k){
        PetscCall(advance(k,cur.v,next.v,ctx));PetscCall(finite_vector(next.v));std::swap(cur.v,next.v);
        if(k%stride==0||k==steps)PetscCall(store(dir,k,cur.v));
    }
    PetscInt size;PetscCall(VecGetSize(initial,&size));
    PetscCall(root_check(comm,[&]{return write_text(dir/"manifest.txt",manifest(id,steps,stride,size));},"Failed to publish checkpoint manifest"));
    PetscFunctionReturn(0);
}
PetscErrorCode replay_distributed_adjoint(const fs::path& dir,const std::string& id,Vec state,Vec parameter,PetscInt steps,PetscInt stride,Mat s0,Vec ju0,Vec jp0,DistributedAdvance advance,DistributedLinearize linearize,void* ctx,Vec gradient,DistributedReplayStats* stats,PetscReal tolerance){
    PetscFunctionBeginUser;PetscCall(arguments(state,id,steps,stride));MPI_Comm comm=PetscObjectComm((PetscObject)state);
    PetscCheck(parameter&&s0&&ju0&&jp0&&gradient&&stats&&advance&&linearize&&gradient!=jp0&&gradient!=parameter&&std::isfinite(tolerance)&&tolerance>=0,comm,PETSC_ERR_ARG_WRONG,"Invalid replay arguments or alias");
    PetscInt size;PetscCall(VecGetSize(state,&size));PetscCall(root_check(comm,[&]{return read_text(dir/"manifest.txt")==manifest(id,steps,stride,size);},"Checkpoint identity, layout or schedule differs"));
    const auto times=schedule(steps,stride);DistributedReplayStats out{};out.disk_checkpoints=static_cast<PetscInt>(times.size());
    VecOwner carry,ju,jp,lambda,end,diff,rpT;PetscCall(VecDuplicate(state,&carry.v));PetscCall(VecDuplicate(state,&ju.v));PetscCall(VecDuplicate(state,&lambda.v));PetscCall(VecDuplicate(state,&end.v));PetscCall(VecDuplicate(state,&diff.v));PetscCall(VecDuplicate(parameter,&jp.v));PetscCall(VecDuplicate(parameter,&rpT.v));
    PetscCall(VecSet(carry.v,0));PetscCall(VecCopy(jp0,gradient));
    for(std::size_t i=times.size()-1;i>0;--i){
        const PetscInt lo=times[i-1],hi=times[i];std::vector<VecOwner> states(static_cast<std::size_t>(hi-lo+1));
        for(auto& x:states)PetscCall(VecDuplicate(state,&x.v));
        PetscCall(restore(dir,lo,states.front().v));
        for(PetscInt k=lo+1;k<=hi;++k){auto j=static_cast<std::size_t>(k-lo);PetscCall(advance(k,states[j-1].v,states[j].v,ctx));PetscCall(finite_vector(states[j].v));++out.recomputed_steps;}
        out.peak_segment_states=std::max(out.peak_segment_states,hi-lo+1);
        PetscCall(restore(dir,hi,end.v));PetscCall(VecWAXPY(diff.v,-1,end.v,states.back().v));
        PetscReal e,n;PetscCall(VecNorm(diff.v,NORM_INFINITY,&e));PetscCall(VecNorm(end.v,NORM_INFINITY,&n));
        PetscCheck(std::isfinite(e)&&e<=tolerance*std::max(PetscReal(1),n),comm,PETSC_ERR_NOT_CONVERGED,"Checkpoint segment replay diverged");
        for(PetscInt k=hi;k>lo;--k){
            auto j=static_cast<std::size_t>(k-lo);KSP A=nullptr;Mat B=nullptr,Rp=nullptr;
            PetscCall(VecSet(ju.v,0));PetscCall(VecSet(jp.v,0));
            PetscCall(linearize(k,states[j-1].v,states[j].v,&A,&B,&Rp,ju.v,jp.v,ctx));
            PetscCheck(A&&B&&Rp,comm,PETSC_ERR_ARG_NULL,"Missing linearization operator");
            PetscCall(VecAXPY(ju.v,1,carry.v));PetscCall(KSPSolveTranspose(A,ju.v,lambda.v));
            KSPConvergedReason reason;PetscCall(KSPGetConvergedReason(A,&reason));PetscCheck(reason>0,comm,PETSC_ERR_NOT_CONVERGED,"Checkpoint adjoint solve failed");
            PetscCall(finite_vector(lambda.v));PetscCall(MatMultTranspose(Rp,lambda.v,rpT.v));
            PetscCall(VecAXPY(gradient,1,jp.v));PetscCall(VecAXPY(gradient,-1,rpT.v));
            PetscCall(MatMultTranspose(B,lambda.v,carry.v));PetscCall(VecScale(carry.v,-1));PetscCall(finite_vector(carry.v));
        }
    }
    PetscCall(VecAXPY(carry.v,1,ju0));PetscCall(MatMultTranspose(s0,carry.v,rpT.v));PetscCall(VecAXPY(gradient,1,rpT.v));PetscCall(finite_vector(gradient));
    *stats=out;PetscFunctionReturn(0);
}
PetscErrorCode replay_distributed_adjoint_hybrid(const fs::path& dir,const std::string& id,Vec state,Vec parameter,
        PetscInt steps,PetscInt stride,PetscInt budget,Mat s0,Vec ju0,Vec jp0,DistributedAdvance advance,
        DistributedLinearize linearize,void* ctx,Vec gradient,HybridReplayStats* stats,PetscReal tolerance){
    PetscFunctionBeginUser;PetscCall(arguments(state,id,steps,stride));MPI_Comm comm=PetscObjectComm((PetscObject)state);
    PetscCheck(parameter&&s0&&ju0&&jp0&&gradient&&stats&&advance&&linearize&&gradient!=jp0&&gradient!=parameter&&
        stride<=1024&&budget>=0&&budget<=64&&std::isfinite(tolerance)&&tolerance>=0,comm,PETSC_ERR_ARG_WRONG,"Invalid hybrid replay setup");
    PetscInt controls[3]{steps,stride,budget},low[3],high[3];PetscCallMPI(MPI_Allreduce(controls,low,3,MPIU_INT,MPI_MIN,comm));
    PetscCallMPI(MPI_Allreduce(controls,high,3,MPIU_INT,MPI_MAX,comm));
    PetscCheck(std::equal(low,low+3,high),comm,PETSC_ERR_ARG_WRONG,"Hybrid checkpoint schedule differs by rank");
    PetscInt size;PetscCall(VecGetSize(state,&size));PetscCall(root_check(comm,[&]{return read_text(dir/"manifest.txt")==manifest(id,steps,stride,size);},"Checkpoint identity, layout or schedule differs"));
    const auto times=schedule(steps,stride);HybridReplayStats out{};out.disk_checkpoints=static_cast<PetscInt>(times.size());
    VecOwner carry,ju,jp,lambda,rpT,end,diff,start;
    for(auto* v:{&carry,&ju,&lambda,&end,&diff,&start})PetscCall(VecDuplicate(state,&v->v));
    PetscCall(VecDuplicate(parameter,&jp.v));PetscCall(VecDuplicate(parameter,&rpT.v));PetscCall(VecSet(carry.v,0));PetscCall(VecCopy(jp0,gradient));
    std::size_t expected=static_cast<std::size_t>(steps),planned=0;
    auto next=[&](PetscInt k,Vec x,Vec y)->PetscErrorCode{
        PetscFunctionBeginUser;PetscCall(advance(k,x,y,ctx));PetscCall(finite_vector(y));++out.recomputed_steps;PetscFunctionReturn(0);
    };
    auto reverse=[&](PetscInt k,Vec before,Vec after)->PetscErrorCode{
        PetscFunctionBeginUser;
        PetscCheck(expected==static_cast<std::size_t>(k),comm,PETSC_ERR_PLIB,"Hybrid reverse order differs");
        --expected;++out.reverse_steps;
        KSP A=nullptr;Mat B=nullptr,Rp=nullptr;PetscCall(VecSet(ju.v,0));PetscCall(VecSet(jp.v,0));
        PetscCall(linearize(k,before,after,&A,&B,&Rp,ju.v,jp.v,ctx));
        PetscCheck(A&&B&&Rp,comm,PETSC_ERR_ARG_NULL,"Missing hybrid linearization");
        PetscCall(VecAXPY(ju.v,1,carry.v));PetscCall(implicit_detail::solve(A,ju.v,lambda.v,true,nullptr));
        PetscCall(finite_vector(lambda.v));PetscCall(MatMultTranspose(Rp,lambda.v,rpT.v));PetscCall(VecAXPY(gradient,1,jp.v));PetscCall(VecAXPY(gradient,-1,rpT.v));
        PetscCall(MatMultTranspose(B,lambda.v,carry.v));PetscCall(VecScale(carry.v,-1.));PetscCall(finite_vector(carry.v));PetscFunctionReturn(0);
    };
    for(std::size_t segment=times.size()-1;segment>0;--segment){
        const PetscInt lo=times[segment-1],hi=times[segment];
        PetscCall(restore(dir,lo,start.v));PetscCall(restore(dir,hi,end.v));out.disk_reads+=2;
        CheckpointPlan plan;int ok=1,all=0;
        try{plan=plan_checkpoints(static_cast<std::size_t>(hi-lo),static_cast<std::size_t>(budget));}catch(...){ok=0;}
        PetscCallMPI(MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,comm));
        PetscCheck(all,comm,PETSC_ERR_MEM,"Hybrid recursive plan construction failed");
        PetscCheck(planned<=std::numeric_limits<std::size_t>::max()-plan.advance_calls,comm,PETSC_ERR_ARG_OUTOFRANGE,"Hybrid recompute count overflow");
        planned+=plan.advance_calls;
        bool endpoint_checked=false;
        std::function<PetscErrorCode(PetscInt,std::size_t,std::size_t,std::size_t,Vec)> visit;
        visit=[&](PetscInt offset,std::size_t n,std::size_t c,std::size_t depth,Vec initial)->PetscErrorCode{
            PetscFunctionBeginUser;
            if(!n)PetscFunctionReturn(0);
            auto split=plan.split[c][n];
            if(!split){
                VecOwner a,b;PetscCall(VecDuplicate(initial,&a.v));PetscCall(VecDuplicate(initial,&b.v));
                for(std::size_t j=n;j>0;--j){
                    PetscCall(VecCopy(initial,a.v));
                    for(std::size_t k=1;k<j;++k){PetscCall(next(offset+static_cast<PetscInt>(k),a.v,b.v));std::swap(a.v,b.v);}
                    PetscInt target=offset+static_cast<PetscInt>(j);PetscCall(next(target,a.v,b.v));
                    if(target==hi){
                        PetscCall(VecWAXPY(diff.v,-1.,end.v,b.v));PetscReal e=0,norm=0;PetscCall(VecNorm(diff.v,NORM_INFINITY,&e));PetscCall(VecNorm(end.v,NORM_INFINITY,&norm));
                        PetscCheck(std::isfinite(e)&&e<=tolerance*std::max(PetscReal(1),norm),comm,PETSC_ERR_NOT_CONVERGED,"Hybrid disk endpoint replay differs");
                        endpoint_checked=true;
                    }
                    PetscCall(reverse(target,a.v,b.v));
                }
            }else{
                {VecOwner middle;PetscCall(VecDuplicate(initial,&middle.v));PetscCall(VecCopy(initial,middle.v));
                 {VecOwner work;PetscCall(VecDuplicate(initial,&work.v));
                  for(std::size_t k=1;k<=split;++k){PetscCall(next(offset+static_cast<PetscInt>(k),middle.v,work.v));std::swap(middle.v,work.v);}}
                 out.peak_extra_memory_checkpoints=std::max(out.peak_extra_memory_checkpoints,depth+1);
                 PetscCall(visit(offset+static_cast<PetscInt>(split),n-split,c-1,depth+1,middle.v));}
                PetscCall(visit(offset,split,c,depth,initial));
            }
            PetscFunctionReturn(0);
        };
        PetscCall(visit(lo,plan.steps,plan.budget,0,start.v));
        PetscCheck(endpoint_checked,comm,PETSC_ERR_PLIB,"Hybrid segment endpoint not checked");
    }
    PetscCheck(expected==0&&out.recomputed_steps==planned&&out.reverse_steps==static_cast<std::size_t>(steps)&&out.peak_extra_memory_checkpoints<=static_cast<std::size_t>(budget),
        comm,PETSC_ERR_PLIB,"Hybrid replay accounting mismatch");
    PetscCall(VecAXPY(carry.v,1.,ju0));PetscCall(MatMultTranspose(s0,carry.v,rpT.v));PetscCall(VecAXPY(gradient,1.,rpT.v));PetscCall(finite_vector(gradient));
    *stats=out;PetscFunctionReturn(0);
}
}
