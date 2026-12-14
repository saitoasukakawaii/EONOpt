# EOPT-154B — physical-coordinate joint native periodic inverse

Depends on PR #16 (native fixed-phase periodic inversion) and PR #17 (joint
least squares). The new scaled_joint.hpp bridge uses ParameterSpace's
existing linear/log transformations exactly once per local Jacobian column.
It preserves shared and reordered global column mappings, per-experiment
weights and explicit holdout separation. fit_scaled_joint uses the existing
bounded whole-training-batch callback budget. Its optimizer gradient and
linearizations are in unit coordinates; returned physical parameters use
the declared bounds and scale. No dense global normal matrix.

The optional native adapter binds the exact local parameter labels of a
periodic model to global columns. It consumes the already whitened residual
and physical Jacobian from the pinned shooting and tangent/adjoint bridge.
Every actual native callback verifies the upstream tangent/adjoint contract;
Gauss–Newton actions use the accepted local Jacobian blocks without additional
model calls. No new event solver, variable-period solver, or clinical claim.

New synthetic periodic fixture:
- Two training circuits have (Ea,Rout)=(0.5,3) and (0.8,4), training weights
  1 and 0.6, shared inlet R, separate prescribed inlet pressures PA/PB.
- Independent holdout has (Ea,Rout)=(0.65,2.7) and uses the second pressure.
  It does not run during fitting.
- Truth (R,PA,PB)=(2.3,11.4,8.7), initial (1.3,7.5,12.3). Each circuit has
  six weighted initial/endpoint/interval/cycle observations.
- Full global normalized Jacobian actions compared with two central
  differences of an independent scalar BE orbit oracle; transpose identity,
  bounded training calls (<=160), projected gradient <=1e-8, physical
  parameter errors <=2e-6, training and holdout objectives <1e-10.

Local strict GCC C++17 test of the scaling bridge used the exact repository
core.hpp, trust_newton.hpp and joint_least_squares.hpp headers and the
ParameterSpace implementation excerpt from src/core.cpp (not a full checkout).
Recovered (1.9999999999999996,2.9999999999999996,-1), objective
2.3665827156630354e-30, projected gradient 3.9400855516757086e-14,
scaled Jacobian FD difference 1.0986788085531916e-10, 14 training callbacks,
holdout objective 3.944304526105059e-31. Uploaded tested blobs:
07ba5c310e2a4f504f4a46010654e0b29b992101 and
bb8d1901a23a4f8c8930b12fbda3534e4585059d.

Separately executed independent Python/SciPy affine RC reference:
rank 3/3, recovered (2.300000000000007,11.400000000000006,8.700000000000012),
training objective 1397.3683898702625 -> 1.7626958260207513e-27,
holdout 1902.2845366456504 -> 2.53366783794943e-28. These are reference
numbers, not native C++ integration results. Native CI still required.

Scope: smooth fixed-phase BE only. No automatic rank certificate,
global minimum, full-field adjoint, checkpointing, or clinical qualification.
