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
| EOPT-13 | Distributed PETSc TAO reduced-space interface | Source + 1/2-rank test; PETSc CI required; real PDE gradients not yet tested |
| EOPT-14 | Forward dual AD, tangent/adjoint providers, Taylor test | Local analytic AD and nonsymmetric tangent/adjoint checks |
| EOPT-15 | Cardio0D/Mesh/EONSim CLI bridges | Parser contracts tested; pinned real executable smoke CI required |

Previous native core was locally tested with GCC Release/UBSan and Clang ASan/UBSan (9 tests). Current additional native methods, runner, AD, CLI and adapters must pass current CTest/CI. Do not reuse evidence after relevant source changes.

Pinned integration baselines:
- EONCardio0D: 3329fa094dbba0f915df2b59367bf9c9a48dc289
- EONMesh: 776b7be71d05ee36279392ed526c6c0835c68453
- EONSim-new: 9b871e446e9a9c592b371c6e89871a089b44dcd4

Outstanding before production acceptance: actual installed third-party builds, Dakota runtime, Slurm job and crash recovery, distributed PDE sensitivity verification, real solver smoke results, license choice. Never merge solely because sources exist.
