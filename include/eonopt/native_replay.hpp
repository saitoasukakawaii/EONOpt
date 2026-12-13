#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <algorithm>

namespace eonopt {
/** One-live-linearization native restart schedule. Checkpoint at 0 is the
 * caller's original initial state; others are fixed-stride accepted steps.
 * For each reverse target, restore its nearest strictly earlier checkpoint,
 * advance to the target, consume derivatives inside the callback, release.
 * Unlike the segment tape or Revolve, no derivative objects persist between
 * reverse steps. Work is O(N*stride); schedule storage is O(1).
 */
struct NativeReplayTask {std::size_t checkpoint_step,target_step;};
class NativeReplayPlan {
    std::size_t steps_,stride_,work_;
    static std::size_t product(std::size_t a,std::size_t b){
        if(b&&a>std::numeric_limits<std::size_t>::max()/b)throw std::overflow_error("native replay count overflow");
        return a*b;
    }
    static std::size_t triangle(std::size_t n){
        if(n==std::numeric_limits<std::size_t>::max())throw std::overflow_error("native replay count overflow");
        return n%2?product(n,(n+1)/2):product(n/2,n+1);
    }
public:
    NativeReplayPlan(std::size_t steps,std::size_t stride):steps_(steps),stride_(stride),work_(0){
        if(!steps||!stride)throw std::invalid_argument("positive replay steps and stride required");
        stride_=std::min(steps_,stride_);
        auto full=product(steps_/stride_,triangle(stride_)),last=triangle(steps_%stride_);
        if(full>std::numeric_limits<std::size_t>::max()-last)throw std::overflow_error("native replay count overflow");
        work_=full+last;
    }
    NativeReplayTask task(std::size_t reverse_index)const{
        if(reverse_index>=steps_)throw std::out_of_range("native replay index");
        auto target=steps_-reverse_index;
        return {((target-1)/stride_)*stride_,target};
    }
    std::size_t steps()const noexcept{return steps_;}
    std::size_t stride()const noexcept{return stride_;}
    std::size_t recomputed_steps()const noexcept{return work_;}
    // Native generation for the final endpoint is not needed for reverse,
    // but native solver publication may retain it as final evidence.
    std::size_t restart_checkpoints()const noexcept{return (steps_-1)/stride_;}
};
}
