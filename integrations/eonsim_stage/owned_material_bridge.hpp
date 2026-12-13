#pragma once
#include <eonsim/owned_young.hpp>
#include <eonopt/petsc_spatial_precision.hpp>
#include <cstdint>

namespace eonopt {
// Optional sparse spatial basis B maps distributed controls to owned cells.
// If B is null, controls already use the owned-cell layout. Stable IDs are
// caller-owned and ordered exactly like local B rows (or local Vec entries).
// No global material field gather. This is a primal bridge; it does not
// define a native FSI parameter derivative or an across-partition index map.
inline PetscErrorCode owned_young_from_controls(Vec controls,Mat B,
    const std::vector<std::int64_t>& ids,std::vector<eonsim::OwnedYoungCell>& field){
    using namespace spatial_detail;
    PetscFunctionBeginUser;
    PetscCheck(controls,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing material controls");
    auto comm=PetscObjectComm((PetscObject)controls);VecWork mapped,domain;
    Vec material=controls;
    if(B){
        PetscCall(MatCreateVecs(B,&domain.v,&mapped.v));
        PetscCall(same_layout(controls,domain.v));PetscCall(MatMult(B,controls,mapped.v));material=mapped.v;
    }
    PetscInt n;PetscCall(VecGetLocalSize(material,&n));
    int valid=ids.size()==static_cast<std::size_t>(n),all=0;
    std::vector<eonsim::OwnedYoungCell> result;
    try{if(valid)result.resize(ids.size());}catch(...){valid=0;}
    PetscCallMPI(MPI_Allreduce(&valid,&all,1,MPI_INT,MPI_MIN,comm));
    PetscCheck(all,comm,PETSC_ERR_ARG_SIZ,"Owned material ID and vector layout mismatch or allocation failure");
    const PetscScalar* data;
    PetscCall(VecGetArrayRead(material,&data));
    for(PetscInt i=0;i<n;++i){
        const auto j=static_cast<std::size_t>(i);const double y=PetscRealPart(data[i]);
        if(ids[j]<0||!(y>0.)||!std::isfinite(y))valid=0;
        result[j]={ids[j],y};
    }
    PetscCall(VecRestoreArrayRead(material,&data));
    PetscCallMPI(MPI_Allreduce(&valid,&all,1,MPI_INT,MPI_MIN,comm));
    PetscCheck(all,comm,PETSC_ERR_ARG_WRONG,"Invalid local material ID or value");
    field.swap(result);PetscFunctionReturn(0);
}
} // namespace eonopt
