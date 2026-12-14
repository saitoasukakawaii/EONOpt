#pragma once
#ifdef EONOPT_HAS_PETSC
#include "eonopt/petsc_spatial_precision.hpp"
#include <cstdint>
#include <climits>
#include <unordered_map>
#include <unordered_set>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>
#include <string>

namespace eonopt {
struct StableMaterialValue {std::int64_t id;double value;};
namespace material_id_detail {
inline std::uint64_t mix(std::uint64_t x){
    x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}
inline PetscErrorCode agree(MPI_Comm comm,int valid,const char* why){
    PetscFunctionBeginUser;int all;PetscCallMPI(MPI_Allreduce(&valid,&all,1,MPI_INT,MPI_MIN,comm));
    PetscCheck(all,comm,PETSC_ERR_ARG_WRONG,"%s",why);PetscFunctionReturn(0);
}
struct Routing {
    std::vector<int> send,recv,sd,rd;
    int ns=0,nr=0;
    PetscErrorCode init(MPI_Comm comm,const std::vector<std::int64_t>& ids){
        PetscFunctionBeginUser;int ranks;PetscCallMPI(MPI_Comm_size(comm,&ranks));
        send.assign(ranks,0);recv.resize(ranks);sd.resize(ranks);rd.resize(ranks);
        int valid=ids.size()<=static_cast<std::size_t>(INT_MAX);
        for(auto id:ids)if(id<0)valid=0;
        PetscCall(agree(comm,valid,"invalid stable IDs or MPI count"));
        for(auto id:ids)++send[mix(static_cast<std::uint64_t>(id))%ranks];
        PetscCallMPI(MPI_Alltoall(send.data(),1,MPI_INT,recv.data(),1,MPI_INT,comm));
        long long a=0,b=0;
        for(int i=0;i<ranks;++i){if(a>INT_MAX||b>INT_MAX)valid=0;else{sd[i]=static_cast<int>(a);rd[i]=static_cast<int>(b);}a+=send[i];b+=recv[i];}
        PetscCall(agree(comm,valid&&a<=INT_MAX&&b<=INT_MAX,"stable ID exchange exceeds MPI int count"));
        ns=static_cast<int>(a);nr=static_cast<int>(b);PetscFunctionReturn(0);
    }
    std::vector<int> positions(const std::vector<std::int64_t>& ids)const{
        auto cursor=sd;std::vector<int> out(ids.size());
        for(std::size_t i=0;i<ids.size();++i)out[i]=cursor[mix(static_cast<std::uint64_t>(ids[i]))%send.size()]++;
        return out;
    }
};
}
// Exact bijection by 64-bit external IDs, independent of old and new
// contiguous PETSc numbering. Source records may be read from any old
// shard, including an old run with a different MPI size. Hash-bucket
// rendezvous distributes source records and target requests; no root
// gathers the entire field. Same global source/target ID set required.
// Output is unchanged if duplicate/missing/extra/nonfinite records fail.
inline PetscErrorCode redistribute_material_by_id(MPI_Comm comm,
    const std::vector<StableMaterialValue>& source,const std::vector<std::int64_t>& target,
    std::vector<double>& output){
    using namespace material_id_detail;
    PetscFunctionBeginUser;
    std::vector<std::int64_t> source_ids;source_ids.reserve(source.size());
    int valid=1;for(const auto& s:source){source_ids.push_back(s.id);if(!std::isfinite(s.value))valid=0;}
    PetscCall(agree(comm,valid,"nonfinite source material"));
    Routing src,dst;PetscCall(src.init(comm,source_ids));PetscCall(dst.init(comm,target));
    auto sp=src.positions(source_ids),dp=dst.positions(target);
    std::vector<std::int64_t> ids(src.ns),received(src.nr),requests(dst.ns),wanted(dst.nr);
    std::vector<double> vals(src.ns),received_vals(src.nr),answers(dst.nr),returned(dst.ns);
    for(std::size_t i=0;i<source.size();++i){ids[sp[i]]=source[i].id;vals[sp[i]]=source[i].value;}
    for(std::size_t i=0;i<target.size();++i)requests[dp[i]]=target[i];
    PetscCallMPI(MPI_Alltoallv(ids.data(),src.send.data(),src.sd.data(),MPI_INT64_T,received.data(),src.recv.data(),src.rd.data(),MPI_INT64_T,comm));
    PetscCallMPI(MPI_Alltoallv(vals.data(),src.send.data(),src.sd.data(),MPI_DOUBLE,received_vals.data(),src.recv.data(),src.rd.data(),MPI_DOUBLE,comm));
    PetscCallMPI(MPI_Alltoallv(requests.data(),dst.send.data(),dst.sd.data(),MPI_INT64_T,wanted.data(),dst.recv.data(),dst.rd.data(),MPI_INT64_T,comm));
    std::unordered_map<std::int64_t,double> table;table.reserve(received.size());
    for(std::size_t i=0;i<received.size();++i)if(!table.emplace(received[i],received_vals[i]).second)valid=0;
    std::unordered_set<std::int64_t> used;used.reserve(wanted.size());
    for(std::size_t i=0;i<wanted.size();++i){
        const auto it=table.find(wanted[i]);
        if(it==table.end()||!used.emplace(wanted[i]).second)valid=0;
        else answers[i]=it->second;
    }
    PetscCall(agree(comm,valid&&used.size()==table.size(),"stable material IDs are duplicate, missing or extra"));
    PetscCallMPI(MPI_Alltoallv(answers.data(),dst.recv.data(),dst.rd.data(),MPI_DOUBLE,returned.data(),dst.send.data(),dst.sd.data(),MPI_DOUBLE,comm));
    std::vector<double> result(target.size());
    for(std::size_t i=0;i<target.size();++i)result[i]=returned[dp[i]];
    output.swap(result);PetscFunctionReturn(0);
}

// Portable per-rank material-only text shards, max_digits10 and exact
// decimal 64-bit IDs. Caller creates a fresh directory and publishes a
// trusted manifest (old rank count, mesh identity, units) externally.
// Shards do not certify the physical mesh or native time-history restart.
inline void write_material_shard(const std::filesystem::path& path,const std::vector<StableMaterialValue>& records){
    std::unordered_set<std::int64_t> ids;
    for(const auto& r:records)if(r.id<0||!std::isfinite(r.value)||!ids.emplace(r.id).second)
        throw std::invalid_argument("invalid material shard record");
    auto temp=path;temp+=".partial";
    if(std::filesystem::exists(path)||std::filesystem::exists(temp))throw std::runtime_error("material shard already exists");
    std::ofstream out;out.exceptions(std::ios::failbit|std::ios::badbit);out.imbue(std::locale::classic());out.open(temp);
    out<<"EONOPT_MATERIAL_V1 "<<records.size()<<'\n'<<std::setprecision(std::numeric_limits<double>::max_digits10);
    for(const auto& r:records)out<<r.id<<' '<<r.value<<'\n';
    out.close();std::filesystem::rename(temp,path);
}
inline std::vector<StableMaterialValue> read_material_shard(const std::filesystem::path& path){
    std::ifstream in(path);in.imbue(std::locale::classic());
    std::string version;std::size_t n;
    if(!(in>>version>>n)||version!="EONOPT_MATERIAL_V1"||n>static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error("invalid material shard header");
    std::vector<StableMaterialValue> out;std::unordered_set<std::int64_t> ids;
    for(std::size_t i=0;i<n;++i){StableMaterialValue r;
        if(!(in>>r.id>>r.value)||r.id<0||!std::isfinite(r.value)||!ids.emplace(r.id).second)
            throw std::runtime_error("invalid material shard record");
        out.push_back(r);
    }
    std::string extra;if(in>>extra||!in.eof())throw std::runtime_error("trailing or unreadable material shard content");
    return out;
}
inline PetscErrorCode restore_material_shards(MPI_Comm comm,const std::filesystem::path& directory,int old_ranks,
    const std::vector<std::int64_t>& target,std::vector<double>& output){
    PetscFunctionBeginUser;int rank,ranks,lo,hi;
    PetscCallMPI(MPI_Comm_rank(comm,&rank));PetscCallMPI(MPI_Comm_size(comm,&ranks));
    PetscCallMPI(MPI_Allreduce(&old_ranks,&lo,1,MPI_INT,MPI_MIN,comm));
    PetscCallMPI(MPI_Allreduce(&old_ranks,&hi,1,MPI_INT,MPI_MAX,comm));
    PetscCheck(lo==hi&&lo>0,comm,PETSC_ERR_ARG_WRONG,"invalid source shard count");
    std::vector<StableMaterialValue> source;int valid=1;
    try{for(long long i=rank;i<old_ranks;i+=ranks){
        auto part=read_material_shard(directory/("rank-"+std::to_string(i)+".txt"));
        source.insert(source.end(),part.begin(),part.end());
    }}catch(...){valid=0;}
    PetscCall(material_id_detail::agree(comm,valid,"missing or invalid source material shard"));
    PetscCall(redistribute_material_by_id(comm,source,target,output));PetscFunctionReturn(0);
}
} // namespace eonopt
#endif
