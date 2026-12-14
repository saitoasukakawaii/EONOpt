#include "eonopt/petsc_posterior.hpp"
#include "eonopt/petsc_prior_woodbury.hpp"
#include <iostream>
using namespace eonopt;
using namespace eonopt::spatial_detail;
namespace {
constexpr std::int64_t first_id=(INT64_C(1)<<54)+17;
double material(PetscInt i){return std::nextafter(100.+.125*i,200.);}
PetscErrorCode identity(MPI_Comm comm,const std::filesystem::path& directory){
    PetscFunctionBeginUser;
    int rank,size;PetscCallMPI(MPI_Comm_rank(comm,&rank));PetscCallMPI(MPI_Comm_size(comm,&size));
    const PetscInt n=41;std::vector<StableMaterialValue> source;
    std::vector<std::int64_t> ids;std::vector<double> expected;
    for(PetscInt i=0;i<n;++i)if(i%size==rank)source.push_back({first_id+i,material(i)});
    for(PetscInt i=n;i-->0;)if((i+1)%size==rank){ids.push_back(first_id+i);expected.push_back(material(i));}
    std::vector<double> recovered;
    PetscCall(redistribute_material_by_id(comm,source,ids,recovered));
    PetscCall(material_id_detail::agree(comm,recovered==expected,"stable ID redistribution mismatch"));
    int ok=1;
    if(rank==0){try{ok=std::filesystem::create_directories(directory)?1:0;}catch(...){ok=0;}}
    PetscCall(material_id_detail::agree(comm,ok,"material shard directory must be new"));
    // Simulated old three-rank shard distribution, restored on current
    // one/two ranks. No dependence on old PETSc index order.
    constexpr int old_ranks=3;
    try{for(int old=rank;old<old_ranks;old+=size){
        std::vector<StableMaterialValue> records;
        for(PetscInt i=n;i-->0;)if(i%old_ranks==old)records.push_back({first_id+i,material(i)});
        write_material_shard(directory/("rank-"+std::to_string(old)+".txt"),records);
    }}catch(...){ok=0;}
    PetscCall(material_id_detail::agree(comm,ok,"material shard write failed"));
    recovered.clear();PetscCall(restore_material_shards(comm,directory,old_ranks,ids,recovered));
    PetscCall(material_id_detail::agree(comm,recovered==expected,"material shard restoration mismatch"));
    auto duplicate=source;if(rank==0)duplicate.push_back(source.front());
    auto missing=source;if(rank==0)missing.pop_back();
    auto wrong=ids;if(rank==0)wrong.front()=first_id+n+100;
    const auto original=recovered;
    PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler,nullptr));
    auto e1=redistribute_material_by_id(comm,duplicate,ids,recovered);
    auto e2=redistribute_material_by_id(comm,missing,ids,recovered);
    auto e3=redistribute_material_by_id(comm,source,wrong,recovered);
    auto e4=restore_material_shards(comm,directory,old_ranks+1,ids,recovered);
    PetscCall(PetscPopErrorHandler());
    PetscCall(material_id_detail::agree(comm,e1!=0&&e2!=0&&e3!=0&&e4!=0&&recovered==original,
        "invalid stable material field was published"));
    PetscCall(PetscPrintf(comm,"MATERIAL_IDENTITY records=%d old_shards=%d new_ranks=%d exact_roundtrip=1 PASS\n",(int)n,old_ranks,size));
    PetscFunctionReturn(0);
}
struct Curvature {
    Mat q=nullptr;Vec u=nullptr,v=nullptr;
    static PetscErrorCode apply(Mat H,Vec x,Vec y){
        PetscFunctionBeginUser;void* raw=nullptr;PetscCall(MatShellGetContext(H,&raw));
        auto& c=*static_cast<Curvature*>(raw);PetscScalar a,b;
        PetscCall(MatMult(c.q,x,y));PetscCall(VecDot(c.u,x,&a));PetscCall(VecDot(c.v,x,&b));
        PetscCall(VecAXPY(y,9*a,c.u));PetscCall(VecAXPY(y,2*b,c.v));PetscFunctionReturn(0);
    }
};
PetscErrorCode posterior(MPI_Comm comm){
    PetscFunctionBeginUser;const PetscInt n=24;
    VecWork p,d,u,v,g,h,x,y,z,estimate,se;
    PetscCall(VecCreateMPI(comm,PETSC_DECIDE,n,&p.v));
    for(auto* a:{&d,&u,&v,&g,&h,&x,&y,&z,&estimate,&se})PetscCall(VecDuplicate(p.v,&a->v));
    PetscInt lo,hi,np;PetscCall(VecGetOwnershipRange(p.v,&lo,&hi));PetscCall(VecGetLocalSize(p.v,&np));
    MatWork Q,S,H;
    PetscCall(MatCreateAIJ(comm,np,np,n,n,2,nullptr,1,nullptr,&Q.v));
    PetscCall(MatCreateAIJ(comm,np,np,n,n,2,nullptr,1,nullptr,&S.v));
    for(PetscInt i=lo;i<hi;++i){
        const PetscInt other=i%2?i-1:i+1;
        // Independent exact block inverse of [[2,.5],[.5,3]].
        PetscCall(MatSetValue(Q.v,i,i,i%2?3.:2.,INSERT_VALUES));PetscCall(MatSetValue(Q.v,i,other,.5,INSERT_VALUES));
        PetscCall(MatSetValue(S.v,i,i,(i%2?2.:3.)/5.75,INSERT_VALUES));PetscCall(MatSetValue(S.v,i,other,-.5/5.75,INSERT_VALUES));
        PetscCall(VecSetValue(p.v,i,std::cos(.2*i),INSERT_VALUES));PetscCall(VecSetValue(d.v,i,std::sin(.3*i),INSERT_VALUES));
        PetscCall(VecSetValue(u.v,i,1./std::sqrt(double(n)),INSERT_VALUES));
        PetscCall(VecSetValue(v.v,i,std::cos(.17*i)/std::sqrt(double(n)),INSERT_VALUES));
    }
    for(Mat a:{Q.v,S.v}){PetscCall(MatAssemblyBegin(a,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(a,MAT_FINAL_ASSEMBLY));}
    for(Vec a:{p.v,d.v,u.v,v.v}){PetscCall(VecAssemblyBegin(a));PetscCall(VecAssemblyEnd(a));}
    Curvature c{Q.v,u.v,v.v};
    PetscCall(MatCreateShell(comm,np,np,n,n,&c,&H.v));
    PetscCall(MatShellSetOperation(H.v,MATOP_MULT,(void(*)(void))Curvature::apply));
    PetscCall(MatShellSetOperation(H.v,MATOP_MULT_TRANSPOSE,(void(*)(void))Curvature::apply));
    PetscPriorWoodburyInverse pc;PetscCall(pc.initialize(S.v,{u.v,v.v},{9.,2.}));
    PetscCall(MatMult(pc.get(),p.v,x.v));PetscCall(MatMult(H.v,x.v,y.v));PetscCall(VecAXPY(y.v,-1.,p.v));
    PetscReal inverse_error;PetscCall(VecNorm(y.v,NORM_INFINITY,&inverse_error));
    PetscCall(MatMultTranspose(pc.get(),d.v,y.v));PetscScalar a,b;PetscCall(VecDot(x.v,d.v,&a));PetscCall(VecDot(p.v,y.v,&b));
    const double dot_error=std::abs(a-b)/std::max({1.,std::abs(a),std::abs(b)});
    PetscCheck(inverse_error<1e-11&&dot_error<1e-12,comm,PETSC_ERR_PLIB,"General prior Woodbury inverse mismatch");

    // Independent manufactured functional gradients H*p and H*d, whose
    // exact inverse images are p,d. No direct normal matrix in the solver.
    PetscCall(MatMult(H.v,p.v,g.v));PetscCall(MatMult(H.v,d.v,h.v));
    std::vector<std::vector<double>> cov;PetscPosteriorAudit audit;
    PetscPrecisionOptions opts;opts.rtol=1e-10;
    PetscCall(spatial_posterior_covariance(H.v,{g.v,h.v},cov,opts,&audit,nullptr,pc.get()));
    PetscScalar e00,e01,e11;PetscCall(VecDot(g.v,p.v,&e00));PetscCall(VecDot(g.v,d.v,&e01));PetscCall(VecDot(h.v,d.v,&e11));
    const double cov_error=std::max({std::abs(cov[0][0]-e00),std::abs(cov[0][1]-e01),std::abs(cov[1][1]-e11)});
    PetscCheck(cov_error<1e-10&&audit.solves==2&&audit.iterations==2&&audit.max_residual_ratio<=1.,comm,PETSC_ERR_PLIB,"Distributed functional covariance");

    // Analytic marginal variances of the correlated block prior. Use stable
    // IDs in the probes and exact block inverse as the CG preconditioner.
    std::vector<std::int64_t> ids;for(PetscInt i=lo;i<hi;++i)ids.push_back(first_id+i);
    PetscPosteriorAudit diag;PetscCall(spatial_posterior_diagonal(Q.v,estimate.v,se.v,256,20261213,opts,&diag,nullptr,S.v,&ids));
    const PetscScalar *m,*s;PetscCall(VecGetArrayRead(estimate.v,&m));PetscCall(VecGetArrayRead(se.v,&s));
    int good=1;double local_error=0.,max_error;
    for(PetscInt i=lo;i<hi;++i){
        double error=std::abs(m[i-lo]-(i%2?2.:3.)/5.75);
        local_error=std::max(local_error,error);
        if(!(s[i-lo]>0.)||error>5*s[i-lo]+1e-12)good=0;
    }
    PetscCall(VecRestoreArrayRead(se.v,&s));PetscCall(VecRestoreArrayRead(estimate.v,&m));
    PetscCall(material_id_detail::agree(comm,good,"Hutchinson correlated covariance mismatch"));
    PetscCallMPI(MPI_Allreduce(&local_error,&max_error,1,MPI_DOUBLE,MPI_MAX,comm));
    PetscCheck(diag.solves==256&&diag.iterations==256&&diag.max_residual_ratio<=1.,comm,PETSC_ERR_PLIB,"Posterior probe accounting");

    // Invalid mode and nonconverged solve must not publish results.
    PetscPriorWoodburyInverse invalid;opts.max_iterations=1;
    auto old=cov;
    PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler,nullptr));
    auto bad=invalid.initialize(S.v,{u.v},{-1.});
    auto failed=spatial_posterior_covariance(H.v,{g.v,h.v},cov,opts);
    PetscCall(PetscPopErrorHandler());
    PetscCheck(bad!=0&&!invalid.get()&&failed!=0&&cov==old,comm,PETSC_ERR_PLIB,"Posterior failure gate");
    PetscCall(PetscPrintf(comm,"DISTRIBUTED_POSTERIOR controls=%d woodbury_inverse=%g transpose=%g functional_covariance=%g diagonal_max_error=%g probes=%llu PASS\n",
        (int)n,(double)inverse_error,dot_error,cov_error,max_error,diag.solves));
    PetscFunctionReturn(0);
}
}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=1;
    try{if(argc!=2)throw std::invalid_argument("fresh material shard directory required");
        rc=identity(PETSC_COMM_WORLD,argv[1])||posterior(PETSC_COMM_WORLD)?1:0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
