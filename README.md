# EONOpt

C++17 scientific parameter sensitivity, UQ, calibration and optimization framework.

## Build

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --parallel 2
    ctest --test-dir build --output-on-failure
    ./build/eonopt_windkessel

Core has no mandatory numerical dependencies. Python 3.10+ is optional for external process orchestration and file-protocol tests.

Native features: bounded linear/log parameters, LHS and Monte Carlo hybrid design, Jansen Sobol, Morris, local Jacobian, weighted residuals, pattern search, uncertainty moments/quantiles, quadratic surrogate, Pareto filtering, forward dual numbers, tangent/adjoint and Taylor tests.

Optional CMake switches: EONOPT_WITH_NLOPT, EONOPT_WITH_CERES, EONOPT_WITH_OPENTURNS, EONOPT_WITH_IPOPT, EONOPT_WITH_PAGMO, EONOPT_WITH_PETSC. Enable only installed backends. Native C++ applications link EONOpt::eonopt. eonopt_cli exports physical sampling points and imports ordered responses. External scripts implement SHA-256 run identity, verified cache, batch workers, Dakota value-only protocol, Slurm array generation and EON solver adapters.

See [execution contracts](docs/execution.md) and [acceptance ledger](docs/roadmap.md). Source existence does not imply third-party or physical-solver validation. The project does not yet have an owner-selected license.

The [architecture review](docs/architecture.md) maps the native library, installed
workbench and evidence replay. It includes the EOPT-174 Jacobian benchmark,
package component names and checks for extending the workbench.

Keep large solver results on the compute server. Reuse previously accepted solver benchmarks when inputs, code and environment are unchanged.

### Compare profile likelihood cutoffs (EOPT-168)

Inspect how sampled intervals and joint contours merge or reach the grid
boundary as the Δχ² cutoff changes. The [profile sweep](docs/gui_view.md#eopt-168--profile-cutoff-sweeps)
replays existing evaluation receipts once per view without launching a solver.
Export a standalone HTML report and switch cutoffs offline.

To try it from the checkout, run the small synthetic double-well example
with Python 3.10+ and open the resulting `report.html` in each new directory.

    python examples/profile_sweep_demo.py curve-demo
    python examples/profile_sweep_demo.py joint-demo --joint

### Design a profile from an inverse fit (EOPT-169)

The [profile designer](docs/gui_view.md#eopt-169--sensitivity-adapted-profile-design)
uses training sensitivities from an audited inverse task to find parameters
whose effects other parameters can compensate for. It selects up to two
axes and exports a budgeted grid for the existing profile controller.
To run a complete synthetic example with an 11 × 11 joint grid, use

    python examples/profile_sweep_demo.py designed-demo --joint --adaptive

Inspect `design-view.json` for the diagnostic, `profile-request.json` for
the proposed coordinates and `report.html` for the computed contours.

### Refine several cutoffs together (EOPT-170)

[Shared profile refinement](docs/gui_view.md#eopt-170--shared-profile-refinement)
uses completed fits to prioritize interval midpoints or whole grid lines.
Multiple cutoffs share each new fit. To preview how a budget of 65 additional
training callbacks would be spent on the joint example above, run

    python tools/profile_regions.py preview --parent designed-demo/run --cutoffs 0.16 0.5 0.9 1.1 --tolerance 0.2 --y-tolerance 0.2 --rounds 3 --max-model-callbacks 65

### Resume locally or distribute refinement rounds (EOPT-171)

Save the multilevel preview above as `refinement-plan.json`. The
[refinement array controller](docs/gui_view.md#eopt-171--checkpointed-refinement-arrays)
can run a few points locally, generate Slurm scripts for the pending
points, and verify each round before selecting the next grid. The final
`regions.json` works with the existing cutoff sweep and offline report.

    python tools/profile_refinement_array.py prepare --plan refinement-plan.json --expected-plan-sha256 DIGEST --root refinement-job
    python tools/profile_refinement_array.py status --root refinement-job

### Stop on observed boundary stability (EOPT-172)

For an exploratory profile, [opt in to an earlier stopping rule](docs/gui_view.md#eopt-172--observed-boundary-stability)
with `--stable-shift`. Both serial and checkpointed runs check every target
after each complete round. Two consecutive stable rounds can avoid further
model calls. Keep the default width rule when you need narrow brackets.

    python tools/profile_regions.py preview --parent curve-demo/run --cutoffs 0.16 0.5 0.9 1.1 --tolerance 0.01 --rounds 5 --max-model-callbacks 56 --stable-shift 0.001

### Continue a completed profile (EOPT-173)

Use a completed refinement as the parent of a new stage. The controller
replays its evidence, retains the original baseline and all sampled
coordinates, and budgets only the new points. For example, after running
the stability example into `stable-curve`, preview a stricter width pass
without the early stop.

    python tools/profile_regions.py preview --parent stable-curve --tolerance 0.01 --rounds 5 --max-model-callbacks 28

See [continuation and accounting](docs/gui_view.md#eopt-173--continue-a-completed-refinement)
for serial runs, checkpointed arrays and comparing the resulting grids.

## Advanced modules (EOPT-16–25)

- `inference.hpp`: Gaussian process, expected improvement, Gaussian likelihood, bounded Metropolis and Fisher information eigenspace.
- `petsc_sensitivity.hpp`: matrix-free distributed directional tangent and transpose adjoint operators.
- `checkpoint.hpp`: deterministic segment checkpoint/recompute discrete adjoint.
- `parallel_pareto.hpp`: asynchronous local thread islands with independent model instances.
- Optional `EONOPT_WITH_SACADO`, `EONOPT_WITH_SUNDIALS` (SUNDIALS 6.x CVODES forward sensitivities).
- `tools/slurm_campaign.py`: durable scheduler submission/status/retry ledger. Unknown outcomes block duplicate submission; do not automatically steal locks.
- `tools/dakota_smoke.py` and `tools/fsi_inverse.py`: actual executable integration benchmarks.

See the [acceptance ledger](docs/roadmap.md) for explicit limitations. Real Slurm access and production-scale coupled FSI adjoint verification require an appropriate compute environment.

### External native-model sensitivity design

`eonopt_cli morris-design SPACE TRAJECTORIES SEED LEVELS` emits physical coordinates in native Morris trajectory order. Evaluate those rows in the same order, then pass one finite scalar per row in a text file to `eonopt_cli morris-index SPACE TRAJECTORIES SEED LEVELS VALUES`. The same EONOpt `morris` kernel generates and replays the trajectories; the latter reports signed mean, mean absolute elementary effect and sample standard deviation. Use the same immutable space, seed, level and trajectory count for both commands. Existing `sobol-design`/`sobol-index` provide Jansen first/total effects. The CLI itself does not invoke an external solver.

### Multi-response replay (EOPT-117–119)

Use the existing design commands once, evaluate each physical row once, and
store a whitespace-delimited response table with **one line per design row**
and a fixed number of finite numeric columns (no header or blank lines).
For example, the two columns can be mean pressure and mean flow.

    eonopt_cli sobol-index-multi space.txt 1000 42 responses.txt
    eonopt_cli morris-index-multi space.txt 20 42 4 responses.txt

The JSON object contains `row_count`, `response_count`, and `results`, ordered
by the input response columns. Each result has the same keys and values as
the corresponding scalar CLI. All columns must pass validation before any
JSON is emitted; a constant Sobol output has undefined indices and is
rejected. Limits: 1,000,000 design rows, 256 columns and 4,000,000 response
cells. Reuse the exact design space, seed and row order; the table itself
does not verify the solver receipt or parameter identity. The CLI only
replays the existing sensitivity kernels; it does not run external solvers.

The existing CTest CLI regression includes scalar equivalence, analytic
linear effects and malformed-table rejection. Current-head build/CI and
real coupled-model application qualification remain separate acceptance gates.

### Identity-bound sensitivity replay (EOPT-120–122)

For out-of-order parallel solver responses, use the [design receipt workbench](docs/design_receipts.md). It binds native design, parameter space and exact CLI binary, reorders rows by identity, and returns named multi-response indices without running extra physical solves.

### Resumable response collection (EOPT-123–125)

Use the [response collection workbench](docs/response_collection.md) to bind a sensitivity design to a declared evaluation identity and ordered output schema, collect immutable response shards from parallel workers, identify missing rows, reject conflicting duplicates, and atomically publish a complete table for the existing native replay. Collection does not invoke the physical solver or recompute accepted samples.

### Fixed pending sensitivity batches (EOPT-126–128)

The [pending-batch workbench](docs/sensitivity_batches.md) exports only missing rows from fixed native-order intervals and validates partial worker responses against the trusted batch before publishing a no-clobber shard. It does not submit jobs or run a solver.

### Local sensitivity execution (EOPT-129–130)

The [local execution controller](docs/local_sensitivity.md) binds the effective external solver request identity, evaluates only pending rows with bounded concurrency, and publishes successful response shards incrementally using the existing verified deterministic cache. Failed rows remain pending for explicit recovery. No automatic scheduler submission or production-cluster qualification is claimed.

### Slurm sensitivity execution (EOPT-131–132)

The [Slurm sensitivity controller](docs/slurm_sensitivity.md) binds pending native row IDs to frozen deterministic array requests, reuses the existing durable scheduler ledger, imports verified partial receipts and retries only explicitly selected terminal states. Actual target-cluster qualification remains separate.

### Sensitivity campaign delivery (EOPT-133–135)

[Finalize and independently verify](docs/sensitivity_delivery.md) complete local or Slurm response campaigns with their evaluation identity, native statistical results and canonical response digests. No additional physical solves are needed.

Independent offline sensitivity statistics audit: [EOPT-136–138](docs/sensitivity_audit.md). Reconstruct Morris/Jansen indices from trusted design geometry and shards without calling the native CLI; reject a rehashed but numerically incorrect delivery.

Offline [sampling uncertainty and convergence diagnostics](docs/sensitivity_sampling.md) (EOPT-139–141): paired-block/trajectory percentile intervals, nested-prefix estimates and audited report identities, without extra physical evaluations.

[EOPT-142–143: checked nested design growth](docs/sensitivity_extension.md) extends a complete audited campaign, preserving old deterministic responses with verified row remapping and explicit additional-row budgets.

[EOPT-144–145: nested two-fidelity Sobol analysis](docs/sensitivity_multifidelity.md) compares actual paired fidelities, supplies an explicitly exploratory moment-difference estimate, and bounds additional high-fidelity whole-block rows by declared row/cost budgets.
