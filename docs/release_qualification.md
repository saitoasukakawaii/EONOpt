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
gates. The multi-coupled evidence was independently audited on its original
runtime during the numerical CI; the offline gate does not re-run that
native conservation or solver kernel. Hashes are not signatures.

An emitted qualification receipt marks only the declared synthetic scope.
production_release_approved is deliberately false. Actual GUI frontend
acceptance, independent measured/literature validation, arbitrary hybrid
closed-loop periodic models and broader operational qualification remain
outside the gate. Missing artifacts, different source SHAs or failed
numerical gates block issuance. The manual workflow does not publish tags,
installers or patient-facing releases.
