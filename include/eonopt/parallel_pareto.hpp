#pragma once
#include "eonopt/advanced.hpp"
#include <future>
#include <mutex>
#include <random>

namespace eonopt {
struct ParallelParetoResult { Matrix parameters, objectives; std::size_t evaluations; };
using ModelFactory=std::function<Model(std::size_t)>;
// Independent asynchronous mutation islands with a shared bounded Pareto archive.
// ModelFactory must create isolated, thread-safe per-island model state.
// Archive migration is schedule-dependent; seeds do not guarantee exact replay.
inline ParallelParetoResult parallel_pareto(const ParameterSpace& space,const ModelFactory& factory,
                std::size_t objectives,std::size_t islands,std::size_t per_island,std::size_t archive_limit,std::uint64_t seed) {
    ensure(bool(factory)&&objectives>=2&&islands>0&&islands<=64&&per_island>0&&archive_limit>=2&&islands<=std::numeric_limits<std::size_t>::max()/per_island,"invalid parallel Pareto setup");
    struct Entry { Vector u,y; };
    std::vector<Entry> archive;std::mutex lock;
    auto dominates=[](const Vector& a,const Vector& b){bool strict=false;for(std::size_t j=0;j<a.size();++j){if(a[j]>b[j])return false;strict|=a[j]<b[j];}return strict;};
    auto publish=[&](Entry e){
        std::lock_guard<std::mutex> guard(lock);
        for(const auto& a:archive)if(a.y==e.y||dominates(a.y,e.y))return;
        archive.erase(std::remove_if(archive.begin(),archive.end(),[&](const Entry& a){return dominates(e.y,a.y);}),archive.end());
        archive.push_back(std::move(e));
        if(archive.size()<=archive_limit)return;
        Vector distance(archive.size());std::vector<std::size_t> order(archive.size());
        for(std::size_t j=0;j<objectives;++j){
            for(std::size_t i=0;i<order.size();++i)order[i]=i;
            std::sort(order.begin(),order.end(),[&](auto a,auto b){return archive[a].y[j]<archive[b].y[j];});
            double range=archive[order.back()].y[j]-archive[order.front()].y[j];if(range<=0)continue;
            distance[order.front()]=distance[order.back()]=std::numeric_limits<double>::infinity();
            for(std::size_t k=1;k+1<order.size();++k)distance[order[k]]+=(archive[order[k+1]].y[j]-archive[order[k-1]].y[j])/range;
        }
        archive.erase(archive.begin()+std::distance(distance.begin(),std::min_element(distance.begin(),distance.end())));
    };
    std::vector<Model> models;for(std::size_t i=0;i<islands;++i){models.push_back(factory(i));ensure(bool(models.back()),"empty island model");}
    std::vector<std::future<void>> jobs;
    for(std::size_t i=0;i<islands;++i)jobs.push_back(std::async(std::launch::async,[&,i]{
        std::mt19937_64 gen(seed+0x9e3779b97f4a7c15ULL*i);std::uniform_real_distribution<double> uniform(0,1);std::normal_distribution<double> normal;
        for(std::size_t k=0;k<per_island;++k){
            Vector u(space.size());bool migrate=k>0&&uniform(gen)<.85;
            if(migrate){std::lock_guard<std::mutex> guard(lock);if(archive.empty())migrate=false;else u=archive[std::uniform_int_distribution<std::size_t>(0,archive.size()-1)(gen)].u;}
            for(double& x:u)x=migrate?std::clamp(x+.12*normal(gen),0.,1.):uniform(gen);
            auto y=models[i](space.denormalize(u));ensure(y.size()==objectives,"island objective dimension");require_finite(y);publish({std::move(u),std::move(y)});
        }
    }));
    std::exception_ptr failure;for(auto& job:jobs){try{job.get();}catch(...){if(!failure)failure=std::current_exception();}}
    if(failure)std::rethrow_exception(failure);
    ParallelParetoResult out{{},{},islands*per_island};
    for(auto& e:archive){out.parameters.push_back(space.denormalize(e.u));out.objectives.push_back(std::move(e.y));}
    return out;
}
} // namespace eonopt
