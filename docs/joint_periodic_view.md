# EOPT-155A — audited periodic joint result view

The installed standard-library Python tool joint_periodic_view.py is
a read-only data adapter for the existing pinned synthetic three-parameter,
fixed-phase smooth BE RC joint-inverse validation fixture. The adjacent
audit_joint_periodic.py is its only non-standard-library dependency.
No native solve, optimization, new measurement or GUI rendering is
performed by the adapter.

## Build and verify

    python joint_periodic_view.py build --summary joint-periodic.csv --rows joint-periodic-rows.csv --view joint-view.json
    python joint_periodic_view.py verify --summary joint-periodic.csv --rows joint-periodic-rows.csv --view joint-view.json

Use the original summary and row evidence from EOPT-154F. Every build
and verify reruns the independent numerical audit of both input files.
No standalone pass flag or self-consistent digest can authorize a view.
The view is canonical JSON with schema eonopt.joint-periodic-view.v1.
It includes SHA-256 identities of the raw summary, raw rows, recomputed
audit and view body. This is not an authenticated or signed execution
receipt. It is a numerical fixture audit, not a patient model or
production or clinical qualification. Verification recomputes the full
canonical view; exact comparison assumes a consistent numerical
runtime. Rebuild against the trusted raw evidence after relocation to a
runtime with different floating-point behavior.

## Data contract

- parameters: ordered names, physical units, initial, synthetic truth,
  recovered estimate, baseline and planned local SD, relative SD change.
- objectives: separate initial/final training and holdout values.
- diagnostics: numerical data rank, independent gradient and Jacobian
  error, reported training callback count.
- local_uncertainty: physical-coordinate covariance and correlation
  matrices, common parameter order, separate baseline and planned results.
- observations: ordered training/holdout channels and physical time
  windows, initial/final weighted residual and final weighted Jacobian in
  normalized parameter coordinates. Residuals are not physical-unit values.
- prospective: candidate costs, declared budget, selection order and
  marginal logdet gains, candidate Jacobians. No candidate residuals or
  acquired measurements. Planned covariance is explicitly not observed.

The view can be read by an external GUI without invoking a solver.
Actual integration into an EONCardio GUI, arbitrary input problem support,
plot widgets and interactive calibration controls are separate tasks.

All inputs and the published output are bounded to 128 KiB.
Build uses atomic publication and rejects source aliases.
Verify rejects missing, duplicate or nonfinite JSON fields and any
mismatch with the recomputed view. Failed input audit preserves an
existing output. Tests exercise relocation using only the two installed
siblings in a path with spaces, recomputation and rehashed tampering,
channel and unit ordering, prospective isolation, and covariance.
Both scripts and this contract install with the EONOpt Python workbench.

Actual local Python tests: five view tests plus five independent audit
regressions (10/10 passed). Exact tested Git blobs:
e507868fb8bbd193df7af5f2fb0886b2a28885b3 /
cd63725cd51189f0fca071cb4f02deb0275b295f.
The auditor was verified against its parent blob
6b0ea4907a5b12713cc4bb828ce685632b411123.
Root CTest and relocated installation smoke checks are registered.
The native periodic CI generates and verifies the view from actual
native evidence, then archives it with the audit. Exact-head full CI
and native integration remain required.
