# EOPT-146–150 — optional native fixed-phase periodic inverse

This isolated integration builds against the qualified EONCardio0D commit
`ffe5a34bdd2a96a44e776d3cc38a38baabc86092` (merged PR #89). It does not upgrade or alter the existing
0D/1D/3D coupling integration pins, default EONOpt library or native integrator.

- **146**: bind a fixed configuration, immutable phase seed, absolute one-beat
  grid and explicit reduced phase chart. Physical parameter bindings currently
  support named resistance and prescribed pressure, with positive resistance.
  Restrict to the supported affine passive/cosine smooth R/RL BE model.
- **147**: use the native shooting fixed-point parameter derivatives, including
  consistent initial algebraic coordinates. Propagate them through each actual
  accepted step and signed transport; cross-check total/terminal derivatives.
- **148**: use the native reverse sweep, adding the periodic initial-state
  pullback (including initial observation cotangents). Compare its gradient
  with the exact weighted Jacobian transpose product. Chain through the
  declared linear/log optimizer coordinate map.
- **149**: weighted observations of the initial phase, accepted step endpoints,
  individual signed branch-volume increments and full-cycle signed transport.
  Validate exact names, units and zero-based step indices. Fit with existing
  box-constrained trust Newton and Gauss–Newton action J^T J v. Cache bounded
  small linearizations, no new orbit solve during Hessian actions; failures
  propagate instead of supplying artificial objective values.
- **150**: independent affine scalar discrete recurrence, native trajectory
  and objective finite-difference checks, independent held-out excitation
  and outlet resistance, raw CSV and standard-library external audit.

Reference fixture: R truth 2.3 mmHg*s/mL, inlet pressure 11.4 mmHg,
initial estimate (1.3, 7.5). Six weighted observations in fixed native
units mmHg, mL and mL/s. Independent training reference objective at
initial estimate 206.74198998709429; held-out objective 325.837855140564.
Local independent Python/SciPy least-squares oracle recovered
(2.300000000000013, 11.400000000000022), objective 9.2090e-28. This is
an independent reference only, not execution of the native integration.
New native acceptance: physical error <=2e-6 per parameter, stationary
projected gradient <=1e-8, train/holdout objectives <1e-10,
full closure and tangent/adjoint checks. Linux native CI pending.

```sh
cmake -S integrations/cardio_periodic -B build-periodic \
  -DEON_CARDIO0D_SOURCE_DIR=/path/to/pinned/EONCardio0D -DCMAKE_BUILD_TYPE=Release
cmake --build build-periodic --target test_periodic_inverse --parallel 2
ctest --test-dir build-periodic -V --output-on-failure
python integrations/cardio_periodic/audit_periodic.py build-periodic/periodic.csv build-periodic/audit.json
```

Limitations: fixed-HR and fixed-phase smooth BE, caller-supplied invariant
chart, no hybrid event shooting, adaptive grids, unknown period, general
full-field adjoint, GUI or clinical inverse qualification. This is a dense
reference with bounded evaluations, not a scalable checkpointed adjoint.
No historical large literature simulations were added or rerun locally.
