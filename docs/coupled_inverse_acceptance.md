# EOPT-157A/B — native coupled inverse and relocated delivery gate

The new test is a manufactured transient 0D–1D resistance inverse, not a
repeat of the upstream forward-only verification and not a patient model.
It pins EONCardioCoupling 759578de, EONCardio0D 01d28533 and EONCardio1D
df4f7c76, matching the upstream multiscale GUI build configuration.
The CI job verifies all three revision IDs and builds the actual
eon-multiscale executable.

- One unknown: inlet resistance, truth 0.14, initial 0.10, bounds
  [0.07,0.23] mmHg*s/mL; Gaussian prior mean 0.10 and SD 1.
- Two separate synthetic source pressure conditions, 80 and 84 mmHg;
  the second is holdout, never used in the optimizer residual.
- The two new native reference runs generate pressure (Pa) and flow
  (m^3/s) at the first arterial cell at 0.004 s. Measurement scales
  1 Pa and 1e-8 m^3/s are declared before fitting.
- 40 training residual evaluations, 46 total declared inverse
  callbacks, plus exactly two separately counted truth model launches.
- Acceptance requires independent stationarity/rank one, recovered
  resistance within 0.002, final training and holdout data objectives
  at most 5% of their initial values, and complete budget evidence.
- Every unique cached evaluation and both reference runs retain native
  raw fields, ledger, interfaces and port exchanges. The upstream
  independent conservation auditor is rerun and endpoint observations
  are reconstructed from raw cell fields and compared with receipts.
- The plan-bound controller, independent receipt audit, zero-dispatch
  replay, audited GUI view and workflow verification are exercised.
  Artifacts are retained even on failure; a signed release or clinical
  qualification is not inferred from these unsigned receipts.

Run with the pinned executable and clean upstream coupling checkout:

    python integrations/coupled_inverse/acceptance.py --runner /path/to/eon-multiscale --coupling-source /path/to/coupling --root new-evidence

The EONOpt core's existing Linux/macOS/Windows installed-workbench smoke
now additionally runs an actual manufactured GUI-bound inverse and
recomputed workflow from a relocated install directory. The native
coupled gate is Linux only. Full production release remains blocked on
exact-head CI, a general arbitrary-model native periodic interface,
larger multi-parameter coupled cases, real measurement validation and
the actual GUI frontend. Do not infer any of those from this test.
No physical acceptance result is claimed until actual CI completes.
