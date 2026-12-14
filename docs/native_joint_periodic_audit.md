# EOPT-154F — independent joint periodic evidence delivery

The existing synthetic native joint-periodic regression writes a summary
CSV and a separate row-evidence CSV. The latter records actual training
and holdout residuals and normalized-coordinate Jacobians from already
computed snapshots, plus the three prospective Jacobian blocks with
empty residual fields. It does not rerun a periodic solve or create
future measurements. The summary includes full physical covariance
matrices before and after the proposed design and each selected
block's marginal log-determinant gain.

The standard-library Python auditor is independent of the C++ solver,
optimizer, QR, and experiment-selection implementation. It reconstructs
the fixed scalar affine BE orbit from products of step factors, computes
complex-step physical derivatives and applies the known normalization
and observation weights. Strict CSV case/row/schema checks reject
missing, duplicate, nonfinite and foreign evidence. It compares the
raw Jacobians and weighted residuals with the reference, reconstructs
the training/holdout objectives and final interior gradient, checks
reported call counts against the declared budget, forms the 3x3
information matrix and independently computes covariance by symmetric
adjugate and inverse residual checks. It reconstructs the cost-aware
D-optimal selection from the raw blocks and checks both covariance
matrices, all SDs, chosen names, costs and gains.

The scope is this pinned, full-rank, three-parameter, smooth fixed-phase
BE synthetic RC fixture. The auditor is not a general model/GUI validator;
reported callback counts are consistency checks, not independent
instrumentation of execution. Prospective covariance is a local
prediction, not observed patient uncertainty. No clinical qualification,
structural identifiability or bounded posterior claim is made.

Run after the native CTest:
    python integrations/cardio_periodic/audit_joint_periodic.py periodic-build/joint-periodic.csv periodic-build/joint-periodic-rows.csv periodic-build/joint-audit.json

The canonical JSON report is versioned and binds SHA-256 hashes of both
inputs and a digest of the report body. Atomic publication preserves a
previous report if auditing fails. The existing native-periodic CI
job must pass both the original and the new independent audit and
archives the raw evidence and audited JSON. The root CTest registers
a standard-library fixture regression independently of native dependencies.

Local Python 3.13.5: five unittest methods passed, covering the
independent numerical reference, adjugate against an analytic matrix,
tampered raw Jacobian or prospective residual, missing evidence,
tampered covariance/gain/selection/call count/objective, duplicate
metric, canonical digest and atomic failure preservation. Exact
locally tested source/test blobs:
6b0ea4907a5b12713cc4bb828ce685632b411123 /
b77bd975ae22a47a45b6151b0e033fdd030c33a0.
Native C++ export changes require current-head CI. Local clone
unavailable due to GitHub DNS failure. No historical simulations rerun.
