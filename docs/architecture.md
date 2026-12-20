# Architecture review · EOPT-174

The review starts at `71c0879` and follows three paths through EONOpt. A
native caller computes a Jacobian, an operator replays a profile through
the GUI workbench, and an external project consumes an installation. The
findings below cover the default library and standard-library workbench.
Optional solvers and cluster execution have separate qualification paths
in the [acceptance ledger](roadmap.md).

## Ownership and data flow

```mermaid
flowchart LR
  App[Native consumer] --> API[EONOpt::eonopt]
  API --> Core[EONOpt::core]
  CLI[eonopt_cli] --> API
  Backends[Isolated backend targets] --> Core
  CLI -->|sampling design| Files[Plans and receipts]
  Task[Python task controllers] --> Runner[eonopt_run]
  Runner -->|approved requests| Model[External model process]
  Model -->|responses| Runner
  Runner --> Files
  Task --> Files
  Files --> Audit[Provider replay and audit]
  Audit --> View[gui_view envelope]
  View --> Workflow[gui_workflow]
  View --> Export[Verified profile report]
```

* **Native library.** `ParameterSpace` owns bounds and coordinate transforms.
  `Evaluator` owns model invocation, budget accounting and response checks.
  Optimizers and derivative code supply validated evaluation points. The
  public headers also contain algorithms compiled by the consumer.
  `integrations/cardio_inverse` and `integrations/cardio_periodic` compile
  `src/core.cpp` directly, so changes to its source dependencies affect
  these builds as well as the top-level CMake project.
* **Process boundary.** The Python workbench uses JSON evidence and command
  invocations. A requested callback can hit a verified cache. Callback
  counts and external process launches have different meanings. The Python
  calibration implementation has its own finite differences. Changes to
  the native Jacobian apply to native clients, including the Ceres adapter.
* **Read-only boundary.** `gui_view.py` maps fixed kinds to providers.
  Providers reconstruct results from evidence. The outer envelope binds
  the provider schema, scope, qualification and payload digest. A workflow
  checks each independently approved envelope. Report export verifies the
  view before writing through the atomic, no-clobber publisher.
* **Backend boundary.** Serial Ipopt and MPI targets carry incompatible
  process ABI tags. Use separate executables when both are required.
  The aggregate target omits Ipopt when PETSc or Sacado is enabled.
  [The consumer fixture](../tests/consumer/CMakeLists.txt) includes an
  opt-in incompatible-link test for installations with both backends.

## Findings and changes

| Impact | Observation at the review baseline | Change and regression coverage |
|---|---|---|
| Numerical correctness | A unit-coordinate perturbation could round to the same physical value as the center. For `f(x) = x[1]` with bounds `[1e16, 1e16+4]` on the second parameter, center 0.5 and step 1e-5, the physical derivative was reported as zero after five calls. | Validate every column in both spaces before invoking the model. The `derivative_plan` test checks zero calls on collapse and derivative 1 with a representable step. |
| Evaluation budget | An invalid perturbation in a late column consumed the baseline and earlier columns. The baseline-reuse entry point validated the response shape after both perturbations. | Both entry points share one plan. Known shape mismatches fail before the first call. A failure inside the model still counts as an attempt. |
| Native overhead | For each of the 2d probes, the implementation copied and transformed all d coordinates. | Transform the center and two values per column, then change and restore one physical coordinate. The evaluator retains ownership of accounting and response checks. |
| Package consumption | The installed configuration called CMake's component checker without setting component availability. A required `core` lookup failed even when the target existed. | Resolve requested components from exported targets. The external consumer requires `core` and `eonopt` and checks an unavailable optional component. |
| Installation drift | Eleven conditional blocks distributed the module and documentation lists across the main build file. A successful source import could hide a missing installed sibling. | One [workbench manifest](../cmake/EONOptWorkbench.cmake), separate [Python test registration](../cmake/EONOptPythonTests.cmake) and an isolated import check for the manifest and relocated installation. |
| Audit cost | A bad final workflow entry could trigger every earlier provider audit. | Resolve all child requests, approval formats, identities and destination exclusions first. The `gui_workflow_contract` test checks zero audits on late structural errors. Content verification still requires replay. |
| Report memory | SVG panels accumulated as strings, then as a joined document and a UTF-8 copy before checking the publication limit. | Encode fragments incrementally into one buffer. Stop at the first fragment crossing the byte limit. `profile_sweep` covers exact-limit and overflow cases with multibyte text. |

## Native derivative contract and benchmark

The public entry points retain their signatures, column order and
second-order central or one-sided formulas. `jacobian` uses 2d+1 callbacks.
`jacobian_from_baseline` uses 2d and trusts the caller to supply the
response for the same center and model. Physical derivatives still use the
transform chain rule. Increase the step or reconsider the bounds when
`std::invalid_argument` names a collapsed physical perturbation. Distinct
points alone do not guarantee an accurate finite difference.

Coordinate preparation and scratch storage scale linearly in d. Filling
the dense matrix still costs O(md) for m outputs, plus the model work.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target eonopt_jacobian_benchmark
```

Run `build/eonopt_jacobian_benchmark` or the executable under
`build/Release` with a multi-configuration generator. The
[benchmark](../examples/jacobian_benchmark.cpp) uses a constant-cost
one-output model, logarithmic parameters and five repetitions. Each
iteration checks the analytical derivative and exact callback count.

One local Windows comparison used the same benchmark with each revision's
own `core.cpp` and headers, MinGW GCC 8.1 and `-std=c++17 -O2`.
Times are median milliseconds per Jacobian.

| Parameters | Callbacks | 71c0879 | EOPT-174 |
|---:|---:|---:|---:|
| 128 | 257 | 4.012 | 0.075 |
| 512 | 1025 | 75.289 | 0.3281 |
| 1024 | 2049 | 365.602 | 0.7051 |

This measures library overhead with a cheap callback. Actual model time
can dominate. Timing is diagnostic and has no pass threshold.

## Installation and extension checks

```sh
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix install
cmake -S tests/consumer -B consumer-build -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build consumer-build --config Release
ctest --test-dir consumer-build -C Release --output-on-failure
python tests/test_installed_workbench.py install/share/eonopt/tools
```

* Use `find_package(EONOpt CONFIG REQUIRED COMPONENTS core)` and link
  `EONOpt::core` for native algorithms. Other component names correspond to
  exported targets, including `eonopt`, `ipopt`, `petsc` and `sacado` when
  built. The installed configuration still discovers dependencies for
  all enabled backends. Selecting a component checks availability.
* Add workbench siblings to the explicit manifest. Keep filenames unique
  in the flat destination. `workbench_layout` checks imports inside
  functions as well as module-level imports, rejects missing siblings and
  cycles, and imports the staged modules with `-I -S -B`. It also resolves
  each lazy GUI provider and checks its schema and build entry point.
  Runtime behavior needs separate integration tests.
* For a native-only install, set `EONOPT_INSTALL_PYTHON_TOOLS=OFF`.
  Source Python tests remain available if testing and Python are enabled.

## Remaining review priorities

1. **Replay provenance.** Plans bind tool files, model inputs, executable
   identities and the inherited environment. A changed environment can
   invalidate historical replay even with unchanged numerical code.
   Preserve the original inputs and environment for reproducible campaigns.
   Keep archive display, exact replay and new execution distinct.
2. **Shared receipt handling.** Profile fitting, serial refinement and
   array workers each check request identity, response digests and callback
   limits. Consolidating these paths needs compatibility fixtures for
   completed plans and interrupted arrays. The controllers bind source
   digests, so unrestricted changes can invalidate existing approvals.
3. **Long histories.** Each continuation replays earlier stages. Rechecking
   all earlier grids for drift at every stage can grow quadratically in the
   stage count. Measure receipt reads and grid reads separately before
   introducing cache reuse. Preserve independent replay and drift detection.
4. **Backend isolation.** The package still resolves third-party dependencies
   at package scope. Splitting backend exports needs a matrix covering
   static and shared linking, isolated consumers, and rejected ABI mixes.
   Native-only tests cannot qualify MPI, Slurm or external physical solvers.
