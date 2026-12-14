# Experiment execution and integration

## Scope and ownership

EONOpt is a C++17 core plus an optional Python 3.10+ standard-library process runner. It owns parameter transformations, sampling, statistics, objectives, derivative interfaces and orchestration. Physics repositories own their residuals and state/mesh solvers. Never label a native fallback as an external backend; disabled dependencies are absent at build time.

### Native design and external response exchange

Create a space.txt with one row per parameter in the exact order used by the runner specification, e.g.:
    
    R 0.2 3 log
    C 0.3 5 log

    eonopt_cli sobol-design space.txt 1000 42 > points.json
    python tools/eonopt_run.py batch spec.json points.json --root /server/runs --workers 4 > batch.json
    python tools/export_values.py batch.json --response-index 0 > values.txt
    eonopt_cli sobol-index space.txt 1000 42 values.txt

The design file contains physical coordinates. Reuse the exact parameter space, N and seed for postprocessing; changing them changes the design identity. A Sobol run evaluates N*(d+2) rows. Keep the ordered receipt list, do not filter failed rows or reorder them. Never reuse Sobol results for different physical distributions. For optimizer callbacks the native C++ Model accepts physical coordinates; expensive external models should use the persistent runner or a project-specific IPC wrapper, not an unmanaged shell command.

### Runner specification

JSON example (replace paths, versions and identities with actual values):

    {
      "parameters":["R","C"],
      "responses":["CO","P_AO"],
      "identity":{"solver_revision":"actual-sha","configuration_id":"case-v1","data_id":"actual-mesh-hash","environment_id":"actual-build-hash","seed":42},
      "command":["/absolute/python3","solver_adapter.py","adapter.json"],
      "inputs":{"solver_adapter.py":"/absolute/tools/solver_adapter.py","adapter.json":"/absolute/adapter.json","template":"/absolute/case.json"},
      "identity_files":["/absolute/eon-cardio0d"],
      "deterministic":true,
      "threads":1,
      "timeout_seconds":3600
    }

Stage every material input including mesh, data, scripts and config; include actual solver executable and any additional dependencies in identity_files or the externally verified environment identity. Environment values are hashed, not logged. Only trusted commands, files and configurations are supported. Do not include credentials in command arguments or identity strings.

Each request is keyed by SHA-256 of canonical inputs, physical values, command, declared identity, executable/file hashes, launcher and environment hash. Successful evaluations are reused only when deterministic=true, matching request and verified response digest. Failed attempts never become hits. Each attempt owns its working directory, raw stdout/stderr, configuration, responses and receipt. The lock directory prevents concurrent duplicate runs; after a crash, inspect owner/job and manually remove a stale lock only after confirming no process remains. No automatic lock stealing. Keep large data on the compute server; do not commit raw solver output to GitHub.

### MPI and Slurm

Set launcher to an explicit argv list, e.g. ["mpiexec","-n","4"] for a directly launched MPI executable. For the EONSim Python adapter use its own launcher property so only the solver is launched with MPI. Pass the required MPI/Slurm environment via inherit_env and environment. Stage the partition files and set -partition for multi-rank EONSim runs. Ensure local workers * ranks * threads do not exceed available resources.

    python tools/eonopt_run.py slurm spec.json points.json --root /server/runs --ranks 4 --workers 8

This prints an sbatch command and writes a job-array script with frozen spec/points. Add --submit only on a configured cluster. Scheduler-specific cancellation, process cleanup and stale locks require cluster validation. No Slurm server was available for local testing. On resume, rerun the same deterministic batch; verified successful rows are reused.

### Dakota

Use a fork analysis driver invoking python tools/dakota_driver.py SPEC CACHE PARAMETERS_FILE RESULTS_FILE. Configure Dakota standard parameters format, value-only ASV, matching variable and response descriptors. Driver rejects gradient/Hessian requests; no native fallback. See https://snl-dakota.github.io/docs/ for the selected Dakota version. The file protocol has unit tests; the Dakota executable itself must be tested separately.

### EON solver adapters

The adapter receives parameters.json in its attempt directory and writes responses.json only after success:
- cardio: patch existing numeric JSON paths, execute eon-cardio0d CASE --out DIR, reject nonzero exits and converged=false; metrics paths refer to case.json summary.
- mesh: patch recipe paths, execute eonmesh build then eonmesh check; extract quality.json metrics.
- sim: replace each explicit @EONOPT:name@ YAML token exactly once, execute eonsim -case CASE -output solution.vtu, require status=success and unique numerical name=value fields. The caller owns physics-specific objective extraction beyond this protocol.

Pinned actual executable smoke tests use tools/integration_smoke.py KIND REPO EXECUTABLE REVISION --root RUNS. These are new parameter points and do not replace solver verification. The smoke script uses declared identities and stores all raw output; it does not claim agreement with clinical data.

### Optimization and differentiation

Ipopt uses a dense objective/constraint Jacobian in physical coordinates transformed to normalized coordinates, finite constraint bounds and limited-memory Hessian. pagmo NSGA-II uses serial callback evaluation and fixed seed, returns nondominated points and actual model-call count. PETSc TAO accepts caller-owned distributed vectors and a collective value/gradient callback; the solver must initialize PETSc and supply correct reduced derivatives. Full-space PDE constraints, adjoint time checkpointing, Sacado/SUNDIALS integration and asynchronous islands are not validated by these first adapters.

The native dual-number AD provider computes one directional pass per parameter. Tangent/adjoint interfaces delegate linear solves to the caller and assume an already converged state. Test gradient consistency with Taylor residuals before using any gradient-based optimizer; no finite difference substitution for an adjoint claim.

### Discrete time-dependent sensitivities
`eonopt/transient.hpp` implements forward tangent propagation and reverse discrete
adjoints for an already converged sequence of implicit residuals
R_k(u_k,u_{k-1},p)=0. The objective is a sum of per-step contributions, including
the initial state. Supply both current-step linear solves (forward/transpose),
previous-state Jacobians, parameter Jacobians and objective derivatives.
Parameter-dependent initial conditions are included. Do not replace an actual
solver's discrete trajectory with an interpolated continuous adjoint.
The regression uses a nonsymmetric backward-Euler evolution, a parameter-dependent
initial condition and terminal plus running costs, checked against central
differences, the forward tangent, and a second-order Taylor residual.
This API is a dense derivative contract for small systems, not a distributed
matrix-free FSI adjoint; checkpoint recomputation and coupled FSI verification
remain separate acceptance requirements.

### Distributed PDE-constrained optimization benchmark

The PETSc-enabled test `tao_poisson_control` solves a finite-difference
Dirichlet Poisson source-control problem with actual distributed KSP state and
transpose-adjoint solves inside TAO. Its quadratic objective tracks a sine
eigenmode plus L2 source regularization. The discrete eigenvalue gives an
independent closed-form optimal source; a directional finite difference tests
the adjoint gradient before optimization. The same test runs with one and two
MPI ranks. This is a reduced-space discrete PDE benchmark, not a production FSI
or full-space PDE optimization test.

### Durable Slurm campaigns (EOPT-16)

    python tools/slurm_campaign.py init /server/campaign --spec spec.json --points points.json --workers 8 --ranks 4
    python tools/slurm_campaign.py submit /server/campaign
    python tools/slurm_campaign.py status /server/campaign
    python tools/slurm_campaign.py retry /server/campaign

The campaign freezes spec, point and declared material identities, records submission intent before sbatch, verifies row responses, and retries only rows with a terminal scheduler state or never-submitted rows. Unknown scheduler status never triggers retry. If the sbatch response was lost, inspect the unique eonopt-<intent> job name and use `reconcile /server/campaign --intent TOKEN --job-id ID` only after the scheduler returns the matching complete array. Stale controller, row and evaluation locks require inspection; do not remove them while any worker or child process is alive. The current controller tests use a mocked scheduler and real local subprocesses, not a real Slurm cluster.

### GP and Bayesian inference

`adaptive_gp_search` evaluates an initial unit-coordinate design and sequentially selects previously unseen candidates by expected improvement. Kernel hyperparameters and finite candidate pool are caller supplied. `metropolis` samples a bounded unit-coordinate posterior; include `unit_log_jacobian` for priors specified with respect to physical-coordinate measure. `diagnose_chains` provides classical split R-hat and approximate initial-positive sequence ESS; these are not rank-normalized R-hat or tail ESS. `identify` returns local weighted-Fisher eigenvalues, eigenvectors and rank; singular or weakly identified parameter combinations must not be interpreted as globally identifiable.

### Asynchronous multiobjective search

`parallel_pareto` creates independent per-island Model instances and shares a bounded nondominated archive under a mutex. The archive is a bounded approximation, not a proof of the global front; discarded points may dominate future points. Thread scheduling affects migrations, so a seed alone does not establish exact reproducibility. Consumers using this header should link Threads::Threads. For expensive external solvers, each model must use an isolated persistent evaluation directory.

### Distributed disk-backed discrete adjoint (EOPT-28)

The optional PETSc API in `distributed_checkpoint.hpp` records collectively written binary Vec checkpoints in a new shared directory, with per-file FNV-1a accidental-corruption checks and an identity/schedule manifest published only after completion. Replay validates each segment endpoint, recomputes intermediate states, and applies the caller's KSP transpose solve and B/Rp transpose actions. Only one segment of state vectors is resident during replay. The caller owns the model and must include every accepted-step state/history variable in its state representation, as well as all inputs and runtime identity. The current fixed-layout API does not automatically persist a solver's multistep/FSI internal histories, repartition across incompatible vector layouts, provide cryptographic authenticity or guarantee crash durability on arbitrary filesystems. The new reference test uses a nonsymmetric distributed linear evolution, independent central differences and deliberate checkpoint corruption; actual FSI adjoint integration remains separate.

### Co-installed serial and distributed backends

The combined build retains all eight adapters but does not promise that every
third-party library can share a process. Distribution Ipopt packages can use
sequential MUMPS, which exposes MPI/MUMPS symbols incompatible with an MPI
PETSc process; see https://www.coin-or.org/Ipopt/INSTALL.html (MUMPS note).
The first combined run had MPI termination and PETSc shared-rank failures
despite successful single-backend tests. Do not hide those failures by
skipping MPI tests or forcing a different MPI transport.

The exported `EONOpt::eonopt` aggregate continues to provide the configured
backends for the usual single-backend builds. When PETSc or MPI-enabled Sacado
is enabled together with Ipopt, it deliberately excludes Ipopt.
Use `EONOpt::ipopt` for a separate serial worker executable (it links the
serial-safe `EONOpt::core`), and `EONOpt::petsc` or `EONOpt::sacado` for MPI
workers. The library artifacts are installed side by side. CMake rejects
explicitly mixing these incompatible process-ABI targets. The negative
consumer configuration, dynamic dependency inspection and actual serial/MPI
installed-consumer tests verify this contract. This is conservative even for
custom Ipopt builds with a compatible MUMPS; same-process support would need a
separately qualified build/runtime ABI policy.

### Multistep and scalable FSI optimization
`history.hpp` and `petsc_history.hpp` accept separate residual derivatives with respect to each accepted history state. The distributed implementation maintains only a ring of lag-depth+1 tangent/adjoint RHS vectors. Solver-owned state trajectories are not included in that memory count. BDF2 and first-order generalized-alpha rate maps are fixed-schedule reference implementations. A full FSI implementation must also differentiate the second-order displacement map, constraints, ALE geometry, history updates, and RCR ports; the local EONSim kernel bridge is not an assembled global transpose. `checkpoint_plan.hpp` provides a bounded recursive schedule optimized over its own restricted split policy, not the exact Revolve schedule. `multifidelity.hpp` and `hmc.hpp` add paired two-level GP correction and reflective HMC with fixed mass and warmup-only step adaptation.
 
To run the new refined matching-domain integration study using a qualified upstream EONSim build and activated PETSc runtime:
 
    python tools/fsi_scaled.py /path/to/EONSim-new /path/to/eonsim REVISION --root /server/new-study --resolution 6 --ranks 2
 
Increase resolution/ranks only after allocating resources and verifying mesh and solver runtime. Per-evaluation wall clock includes staging, launcher and output; do not interpret one small two-rank timing as production scaling. The test uses synthetic material recovery, and reuses verified evaluations only with matching request hashes.

### Local contribution actions and callback-only native replay

EONSim-new's opt-in `solve_fsi_history_actions` supplies the exact state
shell, a frozen-geometry assembled preconditioner P and five rectangular
history/endpoint MatShell operators with compressed rank-local contributions.
These do not assemble global exact J or history AIJ matrices in the observer;
they still retain local coefficients and use an assembled P. The old
assembled reference entry is preserved for audit. The actual primal solver
uses its own execution options (the new fixtures explicitly select native
matrix-free/reduced PC).

`eonopt/native_replay.hpp` gives an O(1)-storage fixed-stride restart
schedule. Reverse target k uses checkpoint floor((k-1)/stride)*stride,
replays to k, consumes borrowed operators before returning, then releases
them. For N=6 and stride=2 there are 9 recomputed accepted steps and at most
one live derivative step. This differs from storing all derivatives in a
segment and from exact Revolve. Native EONSim checkpoint contents and
restart signatures remain the authority for physical state. The
cross-repository verification also saves per-step q/H snapshots to disk for
replay checking (not a production storage recommendation).

The new fixture verifies independent true Krylov residuals, full nonlinear
parameter finite differences, local-vs-assembled actions and transpose dot
identities. A refined two-rank inverse uses sparse noisy observations on
odd steps and held-out even steps; no optimizer gradient is computed by
finite differences. It is a synthetic problem, not a patient-specific
validation. A global MUMPS factorization of reduced P is still the reference
adjoint PC; scalable transpose multigrid/Schur, measured RSS and large
multi-node campaigns remain separate acceptance gates.

### Regenerated history and HPC benchmark

`solve_fsi_history_recomputed_actions` regenerates analytic local contribution coefficients every application, keeping sparse index/communication plans and frozen physical data only. Five history operators must report zero retained coefficients. The exact state shell and assembled frozen P are unchanged. The reference pressure Schur correction uses C-D diag(F)^-1 G; lower-block transpose is reverse order. Fixed Galerkin V-cycles use GAMG interpolation, paired Jacobi smoothing and coarse-only direct factors; check transpose identity and actual residuals for each physical block before production deployment.

`replay_distributed_adjoint_hybrid` combines verified binary disk endpoints with bounded recursive memory checkpoints. It is a restricted policy, not exact Revolve. `petsc_field_inverse.hpp` provides a diagonal reaction-coefficient PDE reference for regularized distributed inverse and exact Hessian actions, not a heterogeneous FSI wall model.

For an existing Slurm allocation, run the built integration consumer on the chosen synthetic/refined dual-domain case:
 
    python tools/fsi_action_benchmark.py /path/eonopt_fsi_actions /path/case.yaml \
      --identity-file /path/fluid.msh --identity-file /path/solid.msh \
      --solver-revision EXACT_UPSTREAM_SHA --opt-revision EXACT_EONOPT_SHA \
      --ranks 4 --launcher srun --root /server/new-benchmark
 
Use a qualified activated PETSc/MPI runtime and srun MPI plugin if required. The executable has a bounded derivative layout safety cap; no production multi-node capability is implied. Every additional model dependency must be listed. The run directory is exclusive and retains stdout/stderr and a verified receipt. Linux RSS is the maximum process high-water mark and sum of individual rank high-water marks (not simultaneous aggregate memory). Timing includes primal solve, checkpoint and audit costs. Do not use these small runner measurements as cluster speedup or clinical performance claims.
