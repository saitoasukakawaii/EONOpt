#include "eonopt/native_replay.hpp"
#include <iostream>
#include <stdexcept>
int main(){
    for(std::size_t n=1;n<70;++n)for(std::size_t s=1;s<80;++s){
        eonopt::NativeReplayPlan p(n,s);std::size_t calls=0;
        for(std::size_t i=0;i<n;++i){auto t=p.task(i);if(t.target_step!=n-i||t.checkpoint_step>=t.target_step||
            t.checkpoint_step%p.stride()||t.target_step-t.checkpoint_step>p.stride())return 1;calls+=t.target_step-t.checkpoint_step;}
        if(calls!=p.recomputed_steps()||p.restart_checkpoints()!=(n-1)/p.stride())return 1;
    }
    bool rejected=false;try{eonopt::NativeReplayPlan p(0,1);}catch(const std::invalid_argument&){rejected=true;}
    if(!rejected)return 1;
    rejected=false;try{eonopt::NativeReplayPlan p(std::numeric_limits<std::size_t>::max(),2);}catch(const std::overflow_error&){rejected=true;}
    if(!rejected)return 1;
    std::cout<<"Native replay schedule accounting PASS\n";
}
