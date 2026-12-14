# EOPT-160 — exact-source archived-evidence qualification

This is a release **gate**, not a production release. The core verification
run must pass every dependency (including three-platform installed
workbench, native periodic and cross-repository integrations). The new
two-resistance native coupled run must also pass at the same checkout SHA.
The archived native JSON test preserves the physical MAP task, independent
algebra audit, GUI view and receipt-backed training-only sensitivity sample.

Use the manually dispatched EONOpt archived evidence qualification workflow
with the two successful run IDs and exact tested checkout SHA, or download
the corresponding artifacts and run tools/release_qualification.py.
No model execution is repeated by the qualification gate. It checks source
identity, archived task/result/audit hashes, re-audits the native periodic
rows and GUI view, verifies the training-only sample receipt and raw
multi-coupled field/response hashes and endpoint values, and checks
predeclared recovery, condition, rank, covariance, budget and objective
gates.

## EOPT-160A: relocated raw numerical replay

The offline gate additionally reconstructs each native inventory and
junction balance from archived exchange/ledger CSVs, checks the full
time horizon, staged input and request digests, reference observation
identity, and recomputes the independent inverse receipt audit using
explicit archived specification paths. Original problem bytes and
request identities are never rewritten to achieve relocation. The
recomputed data rank, projected gradient, covariance inverse residual,
condition and covariance summary are checked against the archived
acceptance record. The independent receipt audit rejects any optimizer
or sensitivity record attributed to a held-out experiment. The native
sensitivity sample is also bound to the approved fit request and exact
sample coordinates. No executable, native solver or original checkout
path is needed for these offline checks. Hashes are not signatures.

Six standalone conservation regression methods ran locally, with
exact Git blobs c3283ff3fa889dc49ee8c71ce101c779d9f72404 (source)
and 5756885443f09042ac452e514c8c3d2fd8ee214e (test). The relocated inverse receipt audit also passed all four regression
methods with exact source/test blobs
abc073ed2a10b5f5da2e934b19dd47e8aeda4d5f /
5041565abfd6a69e760179ff172a3439d78d2e0d.

The prior successful single-resistance CI archive (run 49273205187,
artifact 16746150012) was actually downloaded and re-audited locally
without executing archived programs or launching a native solver.
All 18 native cases (2 reference plus 16 inverse evaluations) passed
raw SHA-256 and independent conservation replay; the relocated
receipt audit matched the original audit exactly, with 18 verified
receipts, 16 unique evaluations, data rank 1, projected gradient
5.310484745946198e-08 and covariance inverse residual 0. The exact
artifact SHA-256 and measured maxima are recorded in the companion
receipt at docs/evidence/eopt-160a-single-resistance-reaudit.json. This does not establish the new two-parameter case or
complete same-source release gate; both still require their own CI.
No historical physical simulation rerun.

## EOPT-160C: full-checkout archived replay

The EOPT-160A/B function-excerpt limitation above was closed by a separate
offline review using the complete repository checkout at
`e83db43b3434aa65575410c15d4b84e2339a3ec9`. Its tree is identical to merged
main `f1cdee7fe08b22b3d1e0f81fc981b5c95ca41a26`. The actual `gui_view`
facade built and verified both original single- and two-resistance
archives; the independent receipt auditor verified 18 and 54 receipts,
respectively. All 18 and 47 archived native cases passed reconstructed
conservation checks with their original configured time horizons. The
two-parameter `multi_gate` passed as well. This review used full Python
modules, without copied function excerpts or replacement providers.

The complete `qualify` path also passed using successful core run
49284876328 and multi-parameter run 49284876346. Their core, native
periodic and multi-parameter artifacts all retain original checkout
`0c692ab0707213d44be3d251f8e28d27a9ae5877`; the newer validator revision
is recorded separately. This does not relabel the old numerical runs
as execution of a new checkout. The resulting qualification digest is
`24416c78bb5f3be460f0dfff3da02f250aebfaa71fd9adddb6124fafdcf256e5`.

All five downloaded ZIP hashes matched GitHub artifact metadata, and
all 2,328 extracted original file hashes still matched the archive after
review. `subprocess.Popen` was patched to raise during every replay,
so no native program could be dispatched. The exact inputs, full-checkout
results, validator file hashes and qualification receipt are recorded in
`docs/evidence/eopt-160c-full-checkout-replay.json`. This closes the local
full-checkout replay gap; it is not a local installed-package, actual
graphical frontend, clinical or general production acceptance test.

An emitted qualification receipt marks only the declared synthetic scope.
production_release_approved is deliberately false. Actual GUI frontend
acceptance, independent measured/literature validation, arbitrary hybrid
closed-loop periodic models and broader operational qualification remain
outside the gate. Missing artifacts, different source SHAs or failed
numerical gates block issuance. The manual workflow does not publish tags,
installers or patient-facing releases.

## EOPT-160C — original qualification and later auditor replay

The dual-source archive replay workflow executes the actual original
release_qualification.py at the tested checkout SHA, then the same gate
from the current auditor checkout, on the same three existing artifacts.
It checks successful workflow provenance, exact checkout/PR head
relationship and artifact availability. No archived script, native
binary, optimizer or external model is executed. The separate
qualification_replay.py receipt requires both sealed qualification
payloads to agree exactly, records both source identities, original
receipt hashes and workflow IDs, and never treats a later auditor as
having been simulated at an earlier source. The GitHub run metadata
and artifact IDs are archived alongside the receipts, not treated as
cryptographic execution signatures. The manual workflow requires
explicit successful run IDs and tested SHA. Only the dedicated
eopt-160c-qualification-replay branch has a push trigger for the fixed
previously validated #34 artifacts (49284876328 / 49284876346); expired
or missing artifacts fail closed, and this trigger is not part of
ordinary PR CI. The original exact-source qualification workflow is
unchanged. A replay receipt is not a production release.

The corrected automated workflow completed successfully in run 49310004188
at auditor commit `37da3ee3beb0c0a114fe3ef75c6a6358c08aaf40`. The downloaded
artifact 16761324742 contains both actual qualification receipts and the
dual-source replay receipt. The receipts are byte-identical, the SHA-256
seals recompute, and the three input ZIP SHA-256 values match the manifest
and the locally downloaded original artifacts. The original tested
checkout remains `0c692ab0707213d44be3d251f8e28d27a9ae5877`. See
`docs/evidence/eopt-160c-dual-source-replay.json` for the preserved
automated replay identity. These are archived results, not a numerical
test of the later integration checkout. No model execution was necessary
for the local receipt check.
