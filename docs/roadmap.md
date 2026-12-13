# EOPT-01–15 acceptance ledger

This is an implementation and evidence ledger, not a claim that all features are verified. Local numerical evidence refers to corresponding source blobs; remote CI must pass independently.

| ID | Implementation | Evidence/status |
|---|---|---|
| EOPT-01 | C++17 core, parameter space, evaluator, CMake install | Local native regression |
| EOPT-02 | LHS and hybrid Monte Carlo design | Reproducibility, stratification, block layout |
| EOPT-03 | Sobol Jansen and Morris | Additive and Ishigami analytic comparisons |
| EOPT-04 | Local Jacobian, scaling | Interior/boundary analytic derivatives |
| EOPT-05 | Bound optimization, least squares | Analytic optimum and synthetic Windkessel |
| EOPT-06 | NLopt COBYLA/Nelder-Mead | Source + regression; dependency CI required |
| EOPT-07 | OpenTURNS Jansen | Source + regression; dependency CI required |
| EOPT-08 | Ceres least squares | Source + regression; dependency CI required |
| EOPT-09 | SHA-256 experiment identity, receipts, restart/cache | Local subprocess regression; cluster recovery not validated |
| EOPT-10 | C++ CLI, Python batch, MPI launcher, Slurm arrays | Local design and batch regression; MPI/Slurm actual run pending |
| EOPT-11 | UQ statistics, quadratic surrogate, Dakota value-only driver | Local numerical and parser checks; actual Dakota pending |
| EOPT-12 | Pareto filtering, Ipopt, pagmo NSGA-II | Local Pareto test; actual dependencies pending CI |
| EOPT-13 | Distributed PETSc TAO reduced-space interface; Poisson source-control regression | Quadratic 1/2-rank test passed in earlier CI; new discrete PDE benchmark requires CI |
| EOPT-14 | Forward dual AD, steady and discrete transient tangent/adjoint providers, Taylor test | Nonsymmetric backward-Euler initial/running/terminal cost regression passed on Ubuntu at 11707e8; FSI adjoint remains open |
| EOPT-15 | Cardio0D/Mesh/EONSim CLI bridges | Parser contracts tested; pinned real executable smoke CI required |

Previous native core was locally tested with GCC Release/UBSan and Clang ASan/UBSan (9 tests). Current additional native methods, runner, AD, CLI and adapters must pass current CTest/CI. Do not reuse evidence after relevant source changes.

Pinned integration baselines:
- EONCardio0D: 3329fa094dbba0f915df2b59367bf9c9a48dc289
- EONMesh: 776b7be71d05ee36279392ed526c6c0835c68453
- EONSim-new: 9b871e446e9a9c592b371c6e89871a089b44dcd4

Outstanding before production acceptance: actual installed third-party builds, Dakota runtime, Slurm job and crash recovery, distributed PDE sensitivity verification, real solver smoke results, license choice. Never merge solely because sources exist.

## CI recovery 2026-12-13

- Previous run 49097832836 compiled the pinned EONSim-new executable but failed to run the smoke test. The solver's stderr had not been archived.
- Commit d3be895 uses the pinned MPI launcher and an explicit allowlist for runtime variables; run 49104758012 passed the EONSim integration job (151050709971), as well as both other integrations, Ubuntu/Windows core and six optional backend jobs. See https://github.com/saitoasukakawaii/EONOpt/actions/runs/49104758012 .
- The macos-14 image was retired on 2026-11-02: https://blog.github.com/changelog/2026-10-01-github-actions-macos-14-runner-image-retirement/ . Migrate to macos-15 rather than mark a cancelled job as passing.
- New commits require their own current CI evidence. Do not use the previous successful job to claim the new Poisson control or macOS tests passed.

## EOPT-16–25 implementation and evidence ledger

| ID | Scope | Status at source submission |
|---|---|---|
| 16 | Durable Slurm campaign intents, sacct status, verified receipts and safe retry | Mock scheduler regression; real Slurm cluster/recovery remains unverified |
| 17 | Dakota actual 6.22 fork multidimensional study | Executable CI added; await result; not a substitute for sensitivity/optimizer qualification |
| 18 | PETSc distributed MatShell tangent/transpose adjoint actions | 1/2 rank regression passed at 1116936 |
| 19 | Deterministic segment checkpoint replay | Reference in-memory implementation, replay divergence rejection and independent FD; production disk/MPI FSI checkpoints pending |
| 20 | Optional Sacado vector AD and SUNDIALS 6 CVODES forward sensitivity | Both real dependency CI jobs passed at c1d2274 (run 49105814621); no CVODES/IDAS adjoint claim |
| 21 | Fixed-hyperparameter GP, latent variance, expected improvement, sequential candidate evaluation | Initial analytic regression passed at e57f16a; new adaptive loop pending CI; hyperparameter fitting remains out of scope |
| 22 | Gaussian likelihood, bounded random-walk Metropolis, classical split R-hat and approximate ESS | Gaussian posterior moments regression passed at e57f16a; new diagnostics pending CI; advanced samplers and rank-normalized diagnostics remain out of scope |
| 23 | Asynchronous thread islands with shared bounded Pareto archive | Cross-platform regression at 0d5ef75; not a pagmo island implementation or MPI scheduler |
| 24 | Weighted Fisher information and eigenspace/rank diagnostics | Full/rank-deficient tests passed at e57f16a; local diagnostic only |
| 25 | Actual pinned EONSim elastic FSI synthetic single-material parameter inverse | Actual run 49105940045/job 151054449971 passed: 14 solves, E=112.314453125 vs 112.3; held-out velocity relative error 0.0001306717565; not patient data or production multivariate FSI |

The pinned EOPT-01–15 baseline d5af052 passed all 12 CI jobs in run 49105043947.
Do not relabel interface-only or mocked scheduler tests as production acceptance.

Dakota first runtime attempt downloaded the official archive successfully but failed before invocation because libhdf5_hl.so.100 was missing (run 49105940045). The next attempt installs native RHEL8 HDF5/BLAS/LAPACK/MPI runtime libraries and records ldd output. Archive SHA-256 is pinned to the bytes observed from the official release download in that run; this is an observed checksum, not an independently signed publisher checksum.

At ba1a83a, all three platform core jobs passed 19/19 tests including sequential GP, classical split R-hat/ESS, asynchronous Pareto and campaign recovery. PETSc passed 25/25 at d1ec040, including MatShell tangent/adjoint with 1 and 2 ranks. Slurm account queries must use JobID (array job/task identifiers), not JobIDRaw (raw individual IDs); the controller now explicitly requests JobID and rejects locked rows before retry. Official reference: https://slurm.schedmd.com/sacct.html .

## EOPT-26–30 continuation

- EOPT-26: bounded small-dimensional black-box damped least-squares with explicit budgets and normalized coordinates; regression tests.
- EOPT-27: actual pinned EONSim-new two-parameter elastic FSI inversion of Young modulus and pressure. New six-step trajectory; small deterministic synthetic perturbations, three held-out steps, local weighted Fisher rank. Pending actual CI. Prior one-parameter inverse accepted at 5a3f69d / run 49106298325, not rerun merely to confirm unchanged historical evidence.

- EOPT-28: PETSc distributed fixed-layout binary disk checkpoint and segment adjoint replay, integrity/identity checks and one-/two-rank verification. Real FSI internal history/checkpoint integration remains open.
- EOPT-29: isolated actual Slurm single-node CI with SlurmDBD/MariaDB, real failed array row retry and verified-row reuse. Requires hosted-runner verification; this does not qualify an institutional production cluster.
- EOPT-30: combined build of eight optional numerical backends plus installed-package consumer build and test. Requires current CI evidence.

## EOPT-31–40 continuation
- EOPT-31: narrow actual EONSim kernel consumer, fixed-history partials for inlet pressure, solid Young modulus (three constitutive laws), solid density; state tangent transpose dot test. No assembled global FSI derivative claim. Upstream main pinned at 833b28a.
- EOPT-32–34: generalized multi-lag discrete tangent/adjoint reference and variable BDF2/first-order generalized-alpha augmented state tests. Full FSI projected assembly, second-order wall/mesh/RCR history and reverse solve remain integration gates.

- EOPT-35: collective fixed-layout PETSc multi-history tangent and adjoint with MatShell-compatible lag/parameter actions, ring of depth+1 state vectors.
- EOPT-36: bounded-memory recursive offline checkpoint planning/replay. Restricted recursive cost optimization, not exact Revolve; real FSI history/checkpoint adapters still needed.
- EOPT-37: new transient distributed BDF2 heat/source inverse with 256 controls and 12 steps, true KSP/TAO solves, matrix-free parameter/history operators, tangent/adjoint/FD checks and independent discrete eigenmode optimum. Pending CI; not a full-space or production-scale FSI benchmark.

- EOPT-38: paired two-level autoregressive GP plus discrepancy, finite-candidate high-fidelity expected-improvement selection under explicit evaluation cost budget.
- EOPT-39: unit-cube reflective Hamiltonian Monte Carlo, diagonal mass, warmup-only step adaptation and analytic-gradient callback; correlated Gaussian and reflecting uniform target regression. No NUTS or automatic mass matrix fit.
- Dakota runtime CI: remove the system OpenMPI RPM (and weak dependencies) because official CLI already bundles MPI; first new run failed on Rocky Linux libgfortran/quadmath version skew while installing openmpi-devel. Preserve pinned archive and ldd gate.

- EOPT-40: generated matching-domain Tet4 fixture with configurable resolution and MPI ranks, frozen partition identity, serial/MPI trajectory cross-check, distributed black-box inverse and held-out velocity, wall-clock/receipt evidence. CI exercises 1,944 tetrahedra on two ranks; it is a refined integration benchmark, not production-scale or adjoint FSI qualification.

- Additional EOPT-31/34: exact seven-column RCR stage Jacobian (resistances, compliance, evaluated downstream pressure, capacitor reference, outlet pressure and effective time step) and second-order generalized-alpha wall-map Jacobian, checked against actual pinned EONSim APIs. Augmented second-order oscillator adjoint checks a nonzero initial acceleration parameter derivative, variable steps, running/terminal costs and independent state evolution. These are local/time-map contracts, not a completed assembled global FSI history transpose.

## EOPT-41–45 global stage integration
- EOPT-41: upstream EONSim-new opt-in accepted elastic stage derivative observer, draft PR #145 (c0c480c). Exact projected state tangent and E/solid-density/evaluated-pressure columns; frozen history. No upstream main mutation.
- EOPT-42: actual trial/test constraint projection including ALE trace coefficients, residual and independent fixed-stage FD checks in the consumer.
- EOPT-43: rectangular PETSc parameter-column MatShell with distributed state columns and small replicated parameter input; true transpose via batched VecMDot.
- EOPT-44/45: actual EONSim first accepted step global tangent and transpose-adjoint solve, independent full nonlinear perturbed re-solves, one/two MPI ranks. Pending current CI. This is deliberately first-step with fixed parameter-independent initial history, not a total multi-step FSI gradient or large-scale optimization.
- EOPT-01–40 baseline 01455b0: all 18 CI jobs passed (run 49110485135); EOPT-40 actual 1,944-cell two-rank inverse recovered 123.70849609375 vs 123.7, relative error 6.868305e-5; velocity 7.648694e-5; serial/MPI trajectory difference 4.169155e-16; 15 model calls (run 49110276545/job 151068188978).

## EOPT-46–55 accepted-history continuation
EONSim-new PR #145 adds analytic actual FSI local history derivatives (old velocity, ALE reference, accepted mesh elasticity and tau), the augmented accepted history H and exact frozen-schedule residual/endpoint blocks, and a global state MatShell with on-demand local transpose and separate trial/test projections. EONOpt adds the rectangular implicit-transition tangent/reverse kernels and actual EONSim multi-step serial/two-rank BE, variable BDF2 and generalized-alpha objective-gradient checks against independent full nonlinear re-solves. Native restart segment replay uses actual solver checkpoints, with bounded segment tape; the audit retains full reference states/tape solely to verify results. Fixed pressure and non-retried time schedule; full parameter-dependent initial data and adaptive decisions are not differentiated. RCR and nonmatching cases require actual integration tests. Current source pin dba29c7; CI pending.

- EOPT-51: actual stationary BDF2 and moving-plane generalized-alpha RCR outlet histories and Rp/Rd/C gradient test fixtures, all individual derivatives independently checked.
- EOPT-52: independently generated nonmatching weighted reference projection BE fixture, true three-donor stencils, serial and two MPI ranks; on-demand transpose and total objective derivatives.
- EOPT-55: actual four-step elastic FSI synthetic full-field E/pressure calibration with normalized-coordinate TAO and exact reverse history gradients, independent pre-optimization finite-difference gradient gate. No finite differences in optimization. Current CI pending; production real measurements and scalable checkpoint/PC support not implied.

EOPT-51 fixture correction: run 49112623253 passed 17/19 cross-repository tests, including moving-plane RCR, M94 svFSI, nonmatching BE, and TAO inverse. Stationary RCR BDF2 was rejected before solve because its y-max face intersects the moving fluid-solid interface. Use fixed x-min (tag 1) for stationary RCR and keep y-max as applied pressure; retain all original gradient tolerances and add native BDF2 circuit checkpoint replay. Current rerun required.

## EOPT-56–60 continuation
EOPT-01–55 baseline e6eca8b passed all 19 CI jobs (49113184109) and all 19 actual global FSI CTest cases, including stationary RCR BDF2 and native circuit checkpoint replay. New upstream pin 277c7d8 on PR #145.
- EOPT-56: opt-in local compressed history contribution shells with sparse distributed gathers and reverse ADD_VALUES scatter. Five rectangular blocks no longer assemble global AIJ in action mode. This is partial assembly; retained local coefficients are not zero-storage AD.
- EOPT-57: exact state shell and frozen-geometry native physical block P, forward/transpose GMRES and independently checked true residuals. Current reference PC is MUMPS on the reduced block matrix, not a scalable AMG/Schur transpose qualification.
- EOPT-58: O(1) fixed-stride native replay schedule and bounded callback-only reverse execution, no retained derivative tape. Full state/history snapshots on disk are verification-only; recomputation accounting and native restart consistency checked.
- EOPT-59: actual new refined/moving-RCR, weighted nonmatching and 2,595-cell BDF2 FSI test fixtures, with local action/assembled reference checks, full nonlinear FD, memory-plan and Krylov statistics. Current CI pending; no claim of institutional HPC scaling.

- EOPT-60: sparse physical-DOF synthetic observations (pressure and fluid/solid velocities), bounded deterministic noise, separate odd training/even held-out steps, actual two-rank TAO calibration using callback-local action/transpose and native restart gradients. Independent normalized-gradient FD before optimization. Current CI pending; no clinical validation.

- EOPT-57 extension: reusable fixed lower-block PC of frozen P. Blocks ordered structure, fluid velocity/pressure/ports, ALE; exact transpose of the approximate inverse uses reverse block order and transposed couplings/diagonal factors. New actual first-stage forward/transpose manufactured KSP and PC dot-product tests on refined and nonmatching fixtures. Diagonal factors use MUMPS; no AMG/Schur performance claim.

## EOPT-61–70 continuation
- EOPT-60 at b4b3eb8: 19/19 CI; 27/27 actual FSI tests (49114217673/job 151080684708). Sparse 75-DOF two-rank six-step inverse E=126.2000200056, P=.870000112271; truth 126.2/.87; held-out error 1.39439e-7.
- EOPT-61: upstream 379e317 third regenerated-history backend, per-action local analytic/forward-AD coefficient recomputation, sparse gather index plan only, no persistent history entry coefficients. New actual refined/moving RCR, nonmatching and scaled BDF2 tests verify zero retained entries, transpose identities, independent nonlinear finite differences and native replay. Not reverse-mode AD; frozen physical state and small scalar parameter columns remain stored.
- EOPT-62: optional diagonal Schur correction of fixed lower block PC, pressure block C-D diag(F)^-1 G, exact transpose of the resulting lower-block inverse. Actual 4-block FSI test, diagonal direct factors still MUMPS. No full exact Schur or scalable iterative subsolver claim. General correction hook may be used to investigate interface/added-mass surrogates but is not a qualified physical added-mass PC.

- EOPT-63: fixed linear Galerkin V-cycle using PETSc GAMG interpolation, explicit pre/post Jacobi and coarse direct factor. The same symmetric-order cycle with transposed fine/coarse operators is the exact linear PC transpose. Reusable per-block option in lower PC. New nonsymmetric elliptic 192-DOF serial/two-rank dot/true-residual tests. Actual FSI elliptic subblock qualification and near-nullspace/elasticity tuning remain open.
- EOPT-64: general diagonal Schur correction hook for interface/structural feedback. This is only a numerical surrogate; a physically qualified coupled added-mass PC and comparison against upstream native recipes remain open.

- EOPT-65/66: hybrid distributed disk boundary + bounded recursive in-memory checkpoint replay reuses verified native PETSc binary generations. Strict reverse ordering, first reverse visit verifies disk endpoint, corruption/identity and recomputation accounting, no full segment tape. Existing restricted split policy, not exact Revolve nor EONSim-native HDF5 memory snapshots.
- EOPT-67/68: distributed spatial reaction coefficient inverse reference, symmetric PSD observation/prior precision, exact adjoint gradient and exact reduced Hessian-vector including residual-dependent terms, Gauss-Newton switch, regularized bounded TAO. New 48-control heterogeneous coefficient numerical test with independent full nonlinear gradient/Hessian FD and analytic synthetic field. Not a spatial EONSim Young-modulus implementation.

- EOPT-69: synthetic curved vascular phantom generated from pinned conforming tube mesh, identical piecewise axial shear in fluid/wall, sparse noisy BDF2 inverse using regenerated history gradient. Real patient anatomy/measurements and spatial Young-modulus FSI inversion remain unverified; no clinical data provided.
- EOPT-70: Linux per-rank lifetime peak RSS max and sum (not simultaneous global RSS), 2/4-rank regenerated 2,595-cell CI cases, explicit existing-allocation srun/mpiexec benchmark driver with input/executable checksums, raw log and validated receipt. No institutional cluster job submitted or multi-node scaling claim.

## EOPT-71–75 continuation
- EOPT-71: upstream 3648406, disjoint stable joined-cell Young modulus groups in native elastic FSI, uniform fallback E. Actual material coefficient shared by native residual/tangent, cached and uncached state action and history derivative. Exact new group columns appended after RCR. Native checkpoint signature includes group data. Bounded replicated mapping metadata, not a fully distributed input field.
- EOPT-72: actual refined heterogeneous FSI BDF2 and generalized-alpha two-rank integration, five separate independent nonlinear FD checks, assembled vs regenerated parameter columns, native replay, wrong material restart rejection, and BDF2 synthetic two-group E inverse using exact transient adjoint TAO. Source submitted; current CI pending.

- EOPT-73: actual 2,595-cell FSI extracted solid and ALE elliptic blocks, fixed Galerkin V-cycle and transpose manufactured KSP solves, two MPI ranks. No fallback to direct fine factors.
- EOPT-74: fixed bidirectional physics-block sweep B=L+U(I-P L), with explicit transpose L^T(I-P^T U^T)+U^T. Actual low solid-density FSI, combined u/p fluid block and structure/ALE blocks, compare all-direct block factors vs fixed Galerkin for structure/ALE. Captures both directions of coupling in frozen P; not an exact added-mass Schur complement or a fully no-global-LU solver (fluid block still factored). Pending current CI.

- EOPT-72 audit extension: native cached partial-assembly state action on the new heterogeneous case, and exact native checkpoint mismatch message gate. No homogeneous test tolerance weakening.
- EOPT-75: actual heterogeneous five-parameter FSI Gauss-Newton Hessian-vector at an exact synthetic observation. One tangent propagation produces weighted stage/endpoint observation seeds; separate callback-only reverse replay computes their transpose action and a positive prior precision term. Independent full nonlinear gradient differences at zero residual and two-direction Hessian symmetry/positive curvature. Not the exact nonlinear Hessian away from zero residual, not a fully distributed millions-of-controls solver. Current CI pending.

## EOPT-76–78 local Gaussian uncertainty
- EOPT-76: callback-only preconditioned conjugate gradients for fixed SPD precision actions, fresh true residual before convergence, restart on recursive drift, positive curvature/finite-input gates and action counts. Native parameter vectors are replicated, not distributed PETSc coefficient vectors.
- EOPT-77: local unconstrained Laplace functional variance and seeded Hutchinson inverse-diagonal estimates with sampling standard errors; no clipping of negative finite stochastic estimates and no publication of unconverged solves. Statistical interpretation requires calibrated likelihood/prior precision and an interior MAP; arbitrary objective weights do not imply calibrated uncertainty.
- EOPT-78: distinct actual two-rank heterogeneous FSI test, scale physical coordinates, compute E_group0-E_group1 variance via matrix-free GN precision solves and a verification-only five-column dense Cholesky reference. Current CI pending; no patient posterior or large-scale qualification.
- Local independent C++17 GCC 14.2 UBSan and Clang 17 ASan/UBSan native tests passed using the same source blobs if verified: header 05c3084beb8c9170b84fcdf4307352ccd9df2e75; test 9ad178d1e91a8713f95f2593ddc5ac5cb929645b. Full CMake and upstream FSI integration require CI.

## EOPT-79–82 distributed spatial precision and low-rank curvature
- EOPT-79: borrowed rectangular observation Jacobian Mat/MatShell J, optional symmetric W and Q, distributed H=J^T W J+Q shell, no parameter gather or global normal matrix. Dedicated CG with optional positive Jacobi diagonal, actual residual audit, no unconverged variance publication. Real double PETSc, fixed linear SPD total precision contract.
- EOPT-80 (adapter milestone): rank-local convex sparse material interpolation B with global PETSc parameter indices, remote-column support, exact transpose, constant preservation, collective invalid-row rejection. Solver supplies stable mesh-cell ID to local row binding. This is not EONSim-new native distributed material field support; upstream assembly, partition-independent IDs and checkpoint identity remain open.
- EOPT-81: assembled sparse prior Q=alpha*M+beta*K using caller-supplied mass/stiffness matrices, alpha>0 and beta>=0. Positive-definite mass, PSD stiffness, boundary constraints and units are caller contracts. No claim of native FE assembly, SPDE squared precision, or calibrated prior.
- EOPT-82: distributed deterministic-global-index Rademacher range sketch, two-pass modified Gram-Schmidt, orthonormalized power iteration and small projected PSD Rayleigh-Ritz with explicit Ritz residuals. Storage O(local_n*samples), samples capped at 256. Ordinary PSD eigenspectrum, not prior-whitened/generalized eigenproblem or guaranteed convergence on arbitrary spectra.
- Tests: dedicated one-/two-rank spatial_precision and randomized_ritz CTest fixtures, including independent periodic Fourier solution for a 24-control/48-row map, transpose/constant checks, failed solve/invalid row gates, analytic rank-three MatShell, zero and indefinite cases. Independent NumPy reference calculation (not compiled PETSc tests): Fourier Hx-g max 2.220446049250313e-16, functional variance 3.2039778374558683 (dense solve agrees); seeded sketch rank 3, spectrum 9/4/1, max eigenvector residual 1.6910413304902302e-15. Current environment lacks PETSc/MPI; actual compilation and MPI regressions require current-head CI. No numerical acceptance of C++ backend yet.
- Main and upstream EONSim-new unchanged. Keep draft until current CI and upstream integration evidence close.

## EOPT-83–85 bounded matrix-free trust-region Newton
- EOPT-83: native C++17 callback-only inexact Newton-CG (Steihaug truncated CG) for a fixed symmetric Hessian action per outer iterate, with curvature and trust-sphere truncation, bounded iteration/action/evaluation budgets. No dense Hessian and O(n) work vectors; native replicated coordinates, not a distributed PETSc optimization implementation.
- EOPT-84: trust-region acceptance using the actual projected step's quadratic predicted reduction and independently evaluated objective decrease, adaptive radius, projected Cauchy comparison, exact Hessian or Gauss-Newton action. First-order stationarity only, no global-optimum or second-order certificate.
- EOPT-85: finite box constraints, fixed variables, gradient-sign active set, feasible trial projection, infinity norm of x-P(x-g) as KKT residual. Coordinate scaling is caller-owned. This is a projected reduced-space method, not an exact bound-constrained trust subproblem or a fully qualified large-scale PDE active-set implementation.
- Local actual tests, GCC 14.2 -Werror/UBSan and Clang 17 -Werror/ASan/UBSan, with unchanged exact core header a3ebf0a95926570bd56ebaade9f1c33041239446, new header 5da0f468a2fe7c440088fbcf4e031256c1ec267e and test 295faa8964be58c3a40b2cb5a119d378820ab1ed: interior quadratic J=7.39557e-32, analytic constrained solution (1,-2/3), J=11/6, projected residual 0; indefinite quadratic reaches boundary with negative curvature detection; nonlinear Rosenbrock least squares J=0, projected residual 0, 13 accepted/2 rejected iterations, 75 Hessian actions. Fixed-variable, evaluation/action budget, invalid dimension/gradient and infeasible-initial-point gates passed. Git blobs verified. Full CMake/CI and FSI integration remain pending; no local PETSc/MPI installation.
- Prior EOPT-79–82 PETSc CI was still queued at this snapshot. No upstream or main changes.

## EOPT-86–89 uncertainty, experimental design and fidelity screening
- EOPT-86: small multi-functional covariance G H^{-1} G^T using one independent audited precision solve per gradient, symmetry and nonnegative diagonal checks, no parameter-size covariance. Local linear/delta-method Gaussian approximation, not bounded or nonlinear posterior integration.
- EOPT-87: greedy A-optimal trace reduction and D-optimal logdet gain for independent scalar linearized sensors, updates the precision by each selected rank-one contribution, action-budget accounting and no acceptance of partially scored rounds. Euclidean trace uses caller's parameter coordinates; no global design optimum or correlated-sensor selection claim.
- EOPT-88 adapter milestone: deterministic nested three-fidelity callback screening with preflight unique candidates, strict level quotas/declared cost budget, exact high-fidelity evaluations and independent trust_newton high-fidelity refinement regression. Real 0D/1D/3D FSI solver and parameter/observation contracts still need integration; low-level screening can discard the global high optimum. Screening cost excludes downstream refinement, which uses its own optimizer budget.
- EOPT-89: fixed correlated Gaussian likelihood with SPD measurement covariance R, independent PSD model discrepancy B B^T, supplied mean bias, Cholesky whitening, precision action and log determinant. No data-driven identification of the two noise sources or large-scale distributed covariance.
- Local GCC 14.2 -Werror/UBSan and Clang 17 -Werror/ASan/UBSan actual standalone tests passed with verified header 632e9c2ff0578928d7d26e7d240591d7d043517b and test d1448a17fa97e9ddb5db7928cf5f5f7c2b2af575, exact upstream core/laplace/trust_newton blobs. Analytic covariance functional variance 20/11, symmetry error 0, 9 actions. Both A/D select sensors 0 and 2 (not redundant sensor 1); gains 1.3 and log(10), 10 actions. Correlated Gaussian quadratic 27/8.75, logdet log(8.75); invalid covariance/failure gates. Fidelity 5/3/2 evaluations, declared screening cost 57, best high candidate .75 and refined .78; invalid budget/candidate checks before any callback. New CTest design_uq registered. Full current CI and actual FSI integration remain open; EOPT-90 not claimed.

## EOPT-90–93 actual inverse integration and distributed Newton
- Historical EOPT-01–89 head f0208b5 passed all 19/19 CI jobs (run 49119677929); actual EONSim stage job 151097887200 passed 40/40 CTests. Five-parameter heterogeneous GN gradient FD relative 2.519232030890999e-11, symmetry 2.8082059199677681e-13, functional variance dense-reference relative 3.8198179524065295e-12. Historical evidence only.
- EOPT-90: distinct scaled fixture (subdivisions 6, two MPI ranks, intended 2595 Tet4 cells), four-step BDF2 two-Young-group inverse. Fixed deterministic relative training perturbation 2e-5 on odd time steps; clean even-step holdout, independent initial directional nonlinear FD, projected KKT, parameter recovery and held-out error gates. Actual solver still uses replicated two-group material metadata. No per-cell distributed material field, patient data, large-scale or production acceptance claim. CI pending.
- EOPT-91: native distributed real-double PETSc Vec Steihaug trust-region Newton-CG; fixed free-subspace SPD inverse PC callback, Euclidean trust sphere, negative curvature, projection and Cauchy comparison, actual objective acceptance, projected KKT and Hessian/evaluation budgets. No parameter vector gather inside optimizer. First-order stationarity, not global/second-order minimum.
- EOPT-92: opt-in actual callback-local bidirectional structure/(velocity,pressure)/ALE sweep for FSI tangent and transpose-adjoint GMRES; fixed Galerkin for solid/ALE, MUMPS for fluid block and coarse solves, exact residual audit and iteration reporting. The new no-circuit fixture exercises this in every new inverse gradient and GN Hessian action. Default existing path remains MUMPS reduced P. No exact added-mass PC or production scaling claim.
- EOPT-93: distributed shifted orthonormal Ritz inverse MatShell, (mu I+U diag(lambda) U^T)^-1, positive shift/nonnegative spectrum and collective orthogonality/layout checks, exact linear transpose. This is not a generalized prior-whitened low-rank PC. Borrowed immutable modes must outlive shell. New 48-control serial/two-rank regression includes PC-coupled Newton, negative curvature/fixed box, strict action-budget and invalid-mode gates.
- Independent local NumPy analytic reference (not C++ PETSc execution): 48-control H=2I+50uu^T+7vv^T, exact eigenvalues 2/9/52, target norm 1.9324826286040488 (< radius 2), initial objective 91.72485978025833, inverse residual infinity norm 1.0014491597790908e-14. Current container lacks PETSc/MPI. Three new actual CTest gates registered; compilation and numerical acceptance require current-head CI. Main/upstream unchanged.

## EOPT-94a/95 native owned-field primal and fixed-mesh MPI evidence
- Upstream EONSim-new PR #145 pin 19aad3b7a8f83c1d3811fd205e44464e198e4867: native collective solve_fsi_with_owned_young accepts a complete rank-local stable joined-cell Young field, no replicated groups or global parameter gather. Shared local material selector covers assembled, cached and uncached primal paths. Empty rank-local fields permitted on ranks with no solid ownership. Existing native per-partition checkpoint identity includes local IDs (all 64 bits) and physical coefficients in canonical mesh order; changed material rejected, input row reordering allowed. Existing homogeneous/group APIs unchanged.
- EONOpt owned_material_bridge.hpp maps distributed controls through optional sparse B to owned solid rows (or direct distributed per-cell Vec) without a global gather. Explicit caller-owned stable ID ordering. Actual two-rank FSI verification target compares equivalent group and owned-field assembled/uncached/cached solves, BDF2 native restart with reordered field, single-rank changed material and missing cell rejection.
- EOPT-95: new same-mesh 1/2/4-rank matrix-free cached primal cases, independently assigned per-cell controls via stable IDs, reports global/max-local counts, input-entry bytes (not total memory), max setup/solve wall time and Linux rank RSS. JSON report checks complete rank receipts, control/cell consistency, final velocity tolerance, ownership counts and finite times. CI is a hosted runner and mesh partition preparation is excluded from timing; no cluster speedup, peak simultaneous memory or multi-node performance claim.
- Local actual GCC 14.2 -Werror/UBSan and Clang 17 -Werror/ASan/UBSan binding tests passed 320000 randomized entry checks, exact >2^53 IDs and invalid/duplicate/missing/nonfinite inputs (upstream header blob 70b127ac1961e494149cf795895a52d0147d40bf). Python report tests 2/2 passed including eight failure scenarios (script 38a7a995834113bc5f0b33b3405ebea8199dd05a and test 78b514e2b9ba55e192fdc7220a726169c97f7a15). All local tested blobs verified remotely.
- Important OPEN gates: EOPT-94b native distributed residual/endpoint parameter actions and exact reverse scatter, partition-independent control ordering and adjoint replay, full per-cell material inverse. Native API is primal-only, not a distributed adjoint or optimizer integration claim. EOPT-95 actual rank cases and full current CI require hosted PETSc/MPI; local environment lacks these dependencies. Prior EOPT-90–93 current-head FSI test was still running when checked; do not equate unrelated completed jobs with its acceptance.

## EOPT-94b–94d native material-only history derivative and GN replay
- EOPT-90–93 baseline c3f901c run 49124609143: 18/19 jobs passed, actual FSI job 151113420182 had 40/41 CTests pass. New noisy two-group trust case failed its FSI GN quadratic identity. Raw log does not report q/energy/direction scale, so exact cause is not established. Normalize each nonzero Krylov direction before the FSI tangent/adjoint solves and rescale the action; explicit zero direction handled without solve. This addresses absolute inner-tolerance loss of small directions, preserves the original strict positive-energy gate, and prints q/energy/direction norm on failure. Current actual retest required.
- EOPT-94b/c: upstream EONSim-new PR #145 pin 32d1cff2a8e43b561847f2b1c10b6f2adf46ed6f adds solve_fsi_owned_young_history_actions, material-only parameter Vec in rank-contiguous local solid-cell mesh order, local stable-ID metadata (no replicated names or parameter gather). Fixed density/pressure/RCR and other coefficients. Exact unit-E residual partial with native reduced test projection, same stored-local/regenerated contribution generator for forward/transpose sparse communication; G_p=0. No global material Jacobian allocation, regenerated coefficients not stored. Existing group/scalar history layout unchanged.
- EOPT-94d: extend EONOpt callback-only native fixed-stride replay with owned-field vector and local direction layouts; preserve previous path. New actual four-step heterogeneous per-cell BDF2/alpha two-rank and BDF2 four-rank fixture gates verify material transpose dot product, zero endpoint direct action, stored/regenerated action/gradient agreement, full nonlinear total objective FD, tangent/adjoint identity, native checkpoint replay, GN Hessian-vector vs independent perturbed full nonlinear gradient at zero residual, two-direction symmetry, positive energy, and 1e-10 direction scaling. Verification snapshots and tangent observation seeds are disk-backed; not a fully optimized I/O strategy.
- Current environment lacks PETSc/MPI; no actual new C++ compilation/FSI numerical pass or current-head performance claim. Earlier EOPT-94a/95 CI still running (run 49125726576). Current pins must both pass. No full regularized per-cell inverse or repartition-independent parameter ordering/checkpoint claim; no clinical data, adaptive-schedule differentiation, parameter-dependent initialization or exact nonlinear Hessian away from zero residual. Keep both drafts, no main merge.
