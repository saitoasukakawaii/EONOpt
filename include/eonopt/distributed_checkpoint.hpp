#pragma once
#ifdef EONOPT_HAS_PETSC
#include <petscksp.h>
#include <petscviewer.h>
#include <filesystem>
#include <string>

namespace eonopt {
// Collective fixed-layout distributed checkpoint/adjoint API. All ranks
// supply the same path, identity and step schedule on a shared filesystem.
// The identity must describe model/parameters/mesh/time schedule/build.
// Record creates a new directory exclusively; replay never overwrites it.
// FNV-1a detects accidental file corruption (not cryptographic authenticity).
using DistributedAdvance = PetscErrorCode(*)(PetscInt,Vec,Vec,void*);
// Return borrowed current-step solver A=R_u, B=R_previous, Rp=R_p;
// fill objective derivatives Ju,Jp. They must remain valid until this step
// completes. B and Rp support transpose action. All calls are collective.
using DistributedLinearize = PetscErrorCode(*)(PetscInt,Vec,Vec,KSP*,Mat*,Mat*,Vec,Vec,void*);
struct DistributedReplayStats { PetscInt recomputed_steps=0, peak_segment_states=0, disk_checkpoints=0; };
PetscErrorCode record_distributed_checkpoints(const std::filesystem::path& directory,const std::string& identity,
        Vec initial,PetscInt steps,PetscInt stride,DistributedAdvance advance,void* context);
PetscErrorCode replay_distributed_adjoint(const std::filesystem::path& directory,const std::string& identity,
        Vec state_layout,Vec parameter_layout,PetscInt steps,PetscInt stride,Mat initial_parameter_jacobian,
        Vec initial_objective_state,Vec initial_objective_parameter,DistributedAdvance advance,
        DistributedLinearize linearize,void* context,Vec gradient,DistributedReplayStats* stats,
        PetscReal replay_tolerance=1e-11);
// Disk boundaries plus a bounded recursive in-memory checkpoint schedule per
// segment. No full segment tape; the already published disk endpoint is
// checked at the first reverse visit of each segment. This optimizes within
// the existing restricted recursive policy, not the full Revolve algorithm.
struct HybridReplayStats {
    std::size_t recomputed_steps=0,reverse_steps=0,peak_extra_memory_checkpoints=0;
    PetscInt disk_checkpoints=0,disk_reads=0;
};
PetscErrorCode replay_distributed_adjoint_hybrid(const std::filesystem::path& directory,const std::string& identity,
        Vec state_layout,Vec parameter_layout,PetscInt steps,PetscInt disk_stride,PetscInt memory_budget,
        Mat initial_parameter_jacobian,Vec initial_objective_state,Vec initial_objective_parameter,
        DistributedAdvance advance,DistributedLinearize linearize,void* context,Vec gradient,HybridReplayStats* stats,
        PetscReal replay_tolerance=1e-11);
}
#endif
