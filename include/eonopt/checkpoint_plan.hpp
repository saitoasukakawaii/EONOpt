#pragma once
#include "eonopt/advanced.hpp"
namespace eonopt {
// Offline recursive segment checkpoint schedule. At most 'budget' extra
// checkpoints besides caller-owned initial state and two working states.
// Minimizes advance calls within this restricted recursive policy, not the
// full Revolve algorithm (which can retain endpoints and reschedule stores).
struct CheckpointPlan {std::size_t steps,budget,advance_calls;std::vector<std::vector<std::size_t>> split;};
inline CheckpointPlan plan_checkpoints(std::size_t steps,std::size_t budget){
    ensure(steps>0&&steps<=1024&&budget<=64,"checkpoint planning size limit");budget=std::min(budget,steps-1);
    std::vector<std::vector<std::size_t>> cost(budget+1,std::vector<std::size_t>(steps+1)),split=cost;
    for(std::size_t c=0;c<=budget;++c)for(std::size_t n=1;n<=steps;++n){
        cost[c][n]=n*(n+1)/2;
        if(c)for(std::size_t k=1;k<n;++k){auto candidate=k+cost[c-1][n-k]+cost[c][k];if(candidate<cost[c][n]){cost[c][n]=candidate;split[c][n]=k;}}
    }
    return {steps,budget,cost[budget][steps],std::move(split)};
}
struct CheckpointExecution {std::size_t advances=0,reverse_steps=0,peak_extra_checkpoints=0;};
using PlannedAdvance=std::function<Vector(std::size_t,const Vector&)>;
using PlannedReverse=std::function<void(std::size_t,const Vector&,const Vector&)>;
inline CheckpointExecution execute_checkpoint_plan(const CheckpointPlan& p,const Vector& initial,
        const PlannedAdvance& advance,const PlannedReverse& reverse){
    ensure(p.steps>0&&p.budget<=64&&p.steps<=1024&&p.split.size()==p.budget+1&&!initial.empty()&&bool(advance)&&bool(reverse),"invalid checkpoint plan");
    for(const auto& row:p.split)ensure(row.size()==p.steps+1,"invalid checkpoint split dimensions");require_finite(initial);
    CheckpointExecution result;
    auto step=[&](std::size_t k,const Vector& u){auto x=advance(k,u);ensure(x.size()==initial.size(),"checkpoint state dimension");require_finite(x);++result.advances;return x;};
    std::function<void(std::size_t,std::size_t,std::size_t,std::size_t,const Vector&)> visit;
    visit=[&](std::size_t offset,std::size_t n,std::size_t c,std::size_t depth,const Vector& start){
        if(!n)return;auto k=p.split[c][n];ensure(k<n&&(!k||c),"invalid checkpoint split");
        if(!k){for(std::size_t j=n;j>0;--j){auto u=start;for(std::size_t t=1;t<j;++t)u=step(offset+t,u);auto next=step(offset+j,u);reverse(offset+j,u,next);++result.reverse_steps;}return;}
        {auto middle=start;for(std::size_t t=1;t<=k;++t)middle=step(offset+t,middle);
         result.peak_extra_checkpoints=std::max(result.peak_extra_checkpoints,depth+1);visit(offset+k,n-k,c-1,depth+1,middle);}
        visit(offset,k,c,depth,start);
    };
    visit(0,p.steps,p.budget,0,initial);
    ensure(result.advances==p.advance_calls&&result.reverse_steps==p.steps&&result.peak_extra_checkpoints<=p.budget,"checkpoint plan accounting mismatch");return result;
}
}
