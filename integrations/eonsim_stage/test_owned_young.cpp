#include "action_fixture.hpp"
#include "owned_material_bridge.hpp"
#include <eonopt/petsc_material_identity.hpp>
#include <limits>
using namespace action_fixture;
namespace {
double value(std::int64_t id){return 102.+18.*double(id%3);}
std::vector<OwnedYoungCell> local_field(const MeshPartition& mesh,const Config& c){
    std::vector<OwnedYoungCell> field;
    for(const auto& cell:mesh.cells)if(cell.physical_tag==c.fsi.domains.solid_region)
        field.push_back({cell.global_id,value(cell.global_id)});
    return field;
}
template<class F>void reject(F f){
    bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}
    gate(rejected,"invalid local binding was accepted");
}
void binding_test(){
    const std::int64_t a=(INT64_C(1)<<54)+1,b=a+1;
    auto e=bind_owned_young({b,a},{{a,100.},{b,150.}});
    gate(e==std::vector<double>({150.,100.}),"64-bit ID or permutation binding failure");
    gate(bind_owned_young({},{}).empty(),"empty owned field");
    reject([&]{bind_owned_young({a,b},{{a,100.},{a,150.}});});
    reject([&]{bind_owned_young({a,b},{{a,100.},{b+1,150.}});});
    reject([&]{bind_owned_young({a,b},{{a,100.}});});
    reject([&]{bind_owned_young({a,a},{{a,100.},{b,150.}});});
    reject([&]{bind_owned_young({a},{{a,std::numeric_limits<double>::infinity()}});});
    reject([&]{bind_owned_young({a},{{a,0.}});});
}
void compare_fields(const std::vector<PointField>& a,const std::vector<PointField>& b,double& num,double& den){
    gate(a.size()==b.size(),"field count mismatch");
    for(std::size_t i=0;i<a.size();++i){
        gate(a[i].name==b[i].name&&a[i].components==b[i].components&&a[i].values.size()==b[i].values.size(),"field layout mismatch");
        for(std::size_t j=0;j<a[i].values.size();++j){
            const double d=a[i].values[j]-b[i].values[j];num+=d*d;den+=b[i].values[j]*b[i].values[j];
        }
    }
}
double compare(MPI_Comm comm,const FsiResult& a,const FsiResult& b){
    double local[2]{},global[2]{};
    compare_fields(a.fields,b.fields,local[0],local[1]);compare_fields(a.solid_fields,b.solid_fields,local[0],local[1]);
    MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_SUM,comm);
    gate(global[1]>0&&std::isfinite(global[0])&&std::isfinite(global[1]),"empty or nonfinite FSI fields");
    return std::sqrt(global[0]/global[1]);
}
void configure_action(bool matrix_free,bool partial){
    EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_matrix_free",matrix_free?"true":"false"));
    EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_reduced_pc",matrix_free?"true":"false"));
    EONSIM_PETSC(PetscOptionsSetValue(nullptr,"-fsi_partial_assembly",partial?"true":"false"));
}
void verify(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& root){
    const auto expected=local_field(mesh,c);
    V controls;EONSIM_PETSC(VecCreateMPI(comm,PETSC_DECIDE,3,controls.put()));
    fill(controls.get(),{102.,120.,138.});
    std::vector<std::int64_t> ids;std::vector<eonopt::SpatialBasisRow> rows;
    for(const auto& entry:expected){ids.push_back(entry.cell_id);rows.push_back({{static_cast<PetscInt>(entry.cell_id%3),1.}});}
    eonopt::spatial_detail::MatWork basis;
    EONSIM_PETSC(eonopt::create_spatial_basis(controls.get(),rows,&basis.v));
    std::vector<OwnedYoungCell> field;
    EONSIM_PETSC(eonopt::owned_young_from_controls(controls.get(),basis.v,ids,field));
    gate(field.size()==expected.size(),"bridge field size");
    for(std::size_t i=0;i<field.size();++i)gate(field[i].cell_id==expected[i].cell_id&&field[i].young==expected[i].young,"remote basis to local field");
    // The replicated group representation is used only as an independent
    // equivalent reference in this bounded fixture, not in the native path.
    Config grouped=c;grouped.fsi.young_groups={{102.,{}},{120.,{}},{138.,{}}};
    auto global=read_fsi_domains(c.mesh,c.fsi.domains);
    for(const auto& cell:global.cells)if(cell.physical_tag==c.fsi.domains.solid_region)
        grouped.fsi.young_groups[static_cast<std::size_t>(cell.global_id%3)].cells.push_back(cell.global_id);
    for(auto& g:grouped.fsi.young_groups)std::sort(g.cells.begin(),g.cells.end());
    // Neutral cross-mesh transfer must never bypass the native
    // partition/material signature or the fixed initial-history contract.
    auto reject_collectively=[&](auto&& call,const char* reason){
        int ok=0,all=0;
        try{call();}catch(const std::exception& ex){ok=std::string(ex.what()).find(reason)!=std::string::npos;}
        MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,comm);
        gate(all,"unqualified neutral material/history transfer was not collectively rejected");
    };
    auto transfer=c;transfer.fsi_transfer_export=true;transfer.checkpoint=root/"unqualified-transfer";
    reject_collectively([&]{solve_fsi_with_owned_young(comm,mesh,transfer,field);},"Neutral FSI transfer does not support");
    transfer.fsi_transfer_export=false;transfer.fsi_import_state=root/"not-an-import";
    reject_collectively([&]{solve_fsi_with_owned_young(comm,mesh,transfer,field);},"Neutral FSI transfer does not support");
    auto group_transfer=grouped;group_transfer.fsi_import_state=transfer.fsi_import_state;
    reject_collectively([&]{solve_fsi(comm,mesh,group_transfer);},"Neutral FSI transfer does not support");
    reject_collectively([&]{solve_fsi_history_actions(comm,mesh,transfer,[](const FsiStageLinearizationView&){});},
                         "FSI derivative observers do not support neutral imported initial histories");
    gate(!fs::exists(root/"unqualified-transfer"),"rejected transfer published a checkpoint");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_NEUTRAL_TRANSFER_MATERIAL_GUARDS 4 PASS\n"));
    configure_action(false,false);auto reference=solve_fsi(comm,mesh,grouped);
    auto assembled=solve_fsi_with_owned_young(comm,mesh,c,field);
    const double assembled_error=compare(comm,assembled,reference);
    configure_action(true,false);auto uncached=solve_fsi_with_owned_young(comm,mesh,c,field);
    const double uncached_error=compare(comm,uncached,reference);
    configure_action(true,true);auto cached=solve_fsi_with_owned_young(comm,mesh,c,field);
    const double cached_error=compare(comm,cached,reference);
    gate(std::max({assembled_error,uncached_error,cached_error})<1e-8,"local field differs from equivalent group reference");

    // Native BDF2 checkpoint, reversed input order and changed field on
    // exactly one nonempty rank. Restart must preserve trajectory and
    // reject changed physics collectively.
    auto first=c;first.checkpoint=root/"checkpoint";first.fsi.checkpoint_interval=2;first.stop_after=2;
    solve_fsi_with_owned_young(comm,mesh,first,field);
    auto resumed=c;resumed.restart=generation(first.checkpoint,2);
    std::reverse(field.begin(),field.end());
    auto restart=solve_fsi_with_owned_young(comm,mesh,resumed,field);
    const double replay=compare(comm,restart,cached);gate(replay<1e-8,"owned field checkpoint replay mismatch");
    int rank,size;MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&size);
    int candidate=field.empty()?size:rank,selected;
    MPI_Allreduce(&candidate,&selected,1,MPI_INT,MPI_MIN,comm);gate(selected<size,"no solid material owner");
    auto altered=field;if(rank==selected)altered.front().young+=1.;
    bool changed_rejected=false;
    try{solve_fsi_with_owned_young(comm,mesh,resumed,altered);}catch(const std::exception&){changed_rejected=true;}
    int ok=changed_rejected,all;MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,comm);gate(all,"changed field checkpoint not collectively rejected");
    auto missing=field;if(rank==selected)missing.pop_back();
    bool missing_rejected=false;
    try{solve_fsi_with_owned_young(comm,mesh,c,missing);}catch(const std::exception&){missing_rejected=true;}
    ok=missing_rejected;MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,comm);gate(all,"missing cell not collectively rejected");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_OWNED_YOUNG assembled=%.17g uncached=%.17g cached=%.17g replay=%.17g changed_rejected=%d missing_rejected=%d PASS\n",
        assembled_error,uncached_error,cached_error,replay,int(changed_rejected),int(missing_rejected)));
}
void benchmark(MPI_Comm comm,const MeshPartition& mesh,Config c){
    // No replicated material group/field or derivative columns. Mesh
    // partition construction itself is outside the timed region.
    const double t0=MPI_Wtime();const auto local_entries=local_field(mesh,c);
    std::vector<std::int64_t> ids;ids.reserve(local_entries.size());
    for(const auto& e:local_entries)ids.push_back(e.cell_id);
    V controls;EONSIM_PETSC(VecCreateMPI(comm,static_cast<PetscInt>(ids.size()),PETSC_DECIDE,controls.put()));
    PetscScalar* data;EONSIM_PETSC(VecGetArray(controls.get(),&data));
    for(std::size_t i=0;i<ids.size();++i)data[i]=100.+.001*double(ids[i]%50000);
    EONSIM_PETSC(VecRestoreArray(controls.get(),&data));
    std::vector<OwnedYoungCell> field;EONSIM_PETSC(eonopt::owned_young_from_controls(controls.get(),nullptr,ids,field));
    const double local_setup=MPI_Wtime()-t0;
    unsigned long long local=field.size(),sum,max;
    MPI_Allreduce(&local,&sum,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,comm);
    MPI_Allreduce(&local,&max,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,comm);
    gate(sum>0&&max>0,"empty distributed material");
    configure_action(true,true);
    MPI_Barrier(comm);const auto t=MPI_Wtime();
    auto result=solve_fsi_with_owned_young(comm,mesh,c,field);
    const double elapsed=MPI_Wtime()-t;
    double slowest,setup;MPI_Allreduce(&elapsed,&slowest,1,MPI_DOUBLE,MPI_MAX,comm);
    MPI_Allreduce(&local_setup,&setup,1,MPI_DOUBLE,MPI_MAX,comm);
    int ranks;MPI_Comm_size(comm,&ranks);
    // Report rather than assert speedup; hosted CI is not a controlled HPC node.
    gate(std::isfinite(slowest)&&slowest>0&&std::isfinite(result.velocity),"invalid benchmark");
    EONSIM_PETSC(PetscPrintf(comm,"FSI_OWNED_FIELD_BENCHMARK ranks=%d cells=%lld controls=%llu max_local_controls=%llu input_entry_bytes=%llu max_setup_seconds=%.17g max_solve_seconds=%.17g final_velocity=%.17g PASS\n",
        ranks,(long long)mesh.global_cells,sum,max,max*(unsigned long long)sizeof(OwnedYoungCell),setup,slowest,result.velocity));
    report_rank_peak_rss(comm);
}

// Actual two-rank export and four-rank restore are separate CTest processes.
// This restores material coefficients only, not native accepted time history.
void export_field(MPI_Comm comm,const MeshPartition& mesh,const Config& c,const fs::path& root){
    std::vector<eonopt::StableMaterialValue> records;
    for(const auto& e:local_field(mesh,c))records.push_back({e.cell_id,e.young});
    int rank,size,ok=1;MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&size);
    gate(size==2,"expected two source ranks");
    try{eonopt::write_material_shard(root/("rank-"+std::to_string(rank)+".txt"),records);}catch(...){ok=0;}
    EONSIM_PETSC(eonopt::material_id_detail::agree(comm,ok,"actual FSI material shard write"));
}
void restore_field(MPI_Comm comm,const MeshPartition& mesh,Config c,const fs::path& source){
    auto expected=local_field(mesh,c);std::vector<std::int64_t> ids;
    for(const auto& e:expected)ids.push_back(e.cell_id);
    std::vector<double> values;EONSIM_PETSC(eonopt::restore_material_shards(comm,source,2,ids,values));
    std::vector<OwnedYoungCell> restored;int ok=values.size()==expected.size();
    if(ok)for(std::size_t i=0;i<ids.size();++i){if(values[i]!=expected[i].young)ok=0;restored.push_back({ids[i],values[i]});}
    EONSIM_PETSC(eonopt::material_id_detail::agree(comm,ok,"repartitioned material differs by stable ID"));
    configure_action(true,true);
    auto reference=solve_fsi_with_owned_young(comm,mesh,c,expected);
    auto result=solve_fsi_with_owned_young(comm,mesh,c,restored);
    const double error=compare(comm,result,reference);gate(error<1e-12,"repartitioned material primal mismatch");
    int ranks;MPI_Comm_size(comm,&ranks);gate(ranks==4,"expected four restored ranks");
    unsigned long long local=ids.size(),global;MPI_Allreduce(&local,&global,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,comm);
    EONSIM_PETSC(PetscPrintf(comm,"FSI_MATERIAL_REPARTITION old_ranks=2 new_ranks=4 cells=%lld controls=%llu field_error=%.17g PASS\n",
        (long long)mesh.global_cells,global,error));
}

}
int main(int argc,char** argv){
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 1;int rc=0;
    try{
        gate(argc>=4,"case, fresh directory, verify/benchmark required");auto comm=PETSC_COMM_WORLD;
        fs::path root=argv[2];fresh_directory(comm,root);binding_test();
        auto c=fixture_config(argv[1],root/"unused.vtu");c.fsi.steps=4;c.fsi.solid_law=SolidLaw::neo_hookean;
        c.time_integration.scheme=TimeScheme::bdf2;
        auto mesh=partition(comm,c,root);
        if(std::string(argv[3])=="verify")verify(comm,mesh,c,root);
        else if(std::string(argv[3])=="benchmark")benchmark(comm,mesh,c);
        else if(std::string(argv[3])=="export")export_field(comm,mesh,c,root);
        else if(std::string(argv[3])=="restore"){gate(argc>=5,"source material shard directory required");restore_field(comm,mesh,c,argv[4]);}
        else gate(false,"unknown owned material fixture mode");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';rc=1;MPI_Abort(PETSC_COMM_WORLD,1);}
    if(PetscFinalize())rc=1;return rc;
}
