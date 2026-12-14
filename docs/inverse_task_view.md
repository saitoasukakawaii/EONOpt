# EOPT-155D — audited external inverse task GUI view

This standard-library, read-only projection consumes a completed schema-1
external inverse task prepared with inverse_task.py. It is distinct from
the native joint-periodic view and the Sobol/Morris view.

    python inverse_task_view.py build --root job --view view.json
    python inverse_task_view.py verify --root job --view view.json

Build requires a new output filename in an existing directory supporting
hard links. Publication is atomic and refuses to overwrite any existing
file or symlink. Verify recomputes the full canonical view and rejects even
a rehashed but altered JSON payload. The task remains unchanged; only a
transient cooperative controller lock is used.

Under that lock the tool rechecks the frozen task snapshot and report/audit
digests, runs the existing independent raw receipt and finite-difference
audit, and reconstructs the completion state. It does not dispatch a solver,
submit jobs, or modify archived evidence. It expects trusted, immutable
local evidence and cooperating controllers, not a hostile concurrent writer.

The versioned eonopt.inverse-task-view.v1 schema contains the source task,
state, report and audit digests; independent rank, gradient and receipt
counts; reported termination reason and solver call count; physical
parameter estimates and exact bound flags; and separate ordered training
and holdout experiments. Endpoint predictions come from raw successful
response receipts. Weighted residuals (prediction-observation)/sigma
and half-squared-norm objectives are reconstructed and compared to the
archived objectives. The view contains no execution commands or filesystem
paths. Schema-1 does not declare units; these fields are null.

Local covariance is an unconstrained Gauss-Newton Gaussian approximation.
Standard deviations and correlations are recomputed from the audited
covariance, not copied from the unaudited SD field. These values are not
a bounded posterior or a confidence certificate at active constraints.
The stationary flag is the existing controller definition (reported
convergence plus independent projected-gradient test), not a claim of
global optimality or structural identifiability. Optimizer traces are
intentionally excluded. No authenticated execution, clinical qualification,
or actual GUI rendering is claimed.

Five standalone Python projection tests passed locally, including
malformed endpoints and covariance, training/holdout separation,
nonstationary completion, and atomic no-clobber publication. An actual
manufactured external-model run, view verification, rehashed tampering
and raw receipt tampering regression is registered in CTest. Full local
clone was blocked by GitHub DNS; that integration and cross-platform CI
remain required. No historical physical simulations rerun.
