# Sensitivity campaign delivery (EOPT-133–135)

After completing a local or Slurm sensitivity campaign, use the same trusted
design, collection plan, original parameter-space bytes and native CLI binary.
Keep the accepted immutable shards in a separate directory.

    python tools/sensitivity_delivery.py finalize --cli ./build/eonopt_cli --space space.txt --manifest design.json --plan plan.json --shards-dir shards --output delivery.json

Alternatively pass repeated --shard FILE options. Finalization validates and
collects all native rows, rejects incomplete or conflicting responses, replays
the existing native Morris/Sobol reductions, and atomically publishes a single
eonopt.sensitivity-delivery.v1 JSON document. It does not launch a physical
solver, submit jobs, or call a scheduler.

The delivery binds:

- design_sha256: native design identity (including space and CLI hashes).
- collection_sha256: exact evaluation plan and ordered output metadata.
- evaluation_sha256: the caller's effective evaluation identity.
- responses_sha256: canonical complete responses in native design order.
- sensitivity_sha256: canonical nested eonopt.sensitivity.v1 result.
- delivery_sha256: canonical SHA256 of all fields except delivery_sha256.

The nested sensitivity document retains the existing response-index contract,
including parameter ordering, response names and units. The receipt is
invariant to shard partitioning, arrival order and identical retries, provided
that the canonical accepted response values and plan are unchanged.

To independently check a delivery against its trusted inputs:

    python tools/sensitivity_delivery.py verify --cli ./build/eonopt_cli --space space.txt --manifest design.json --plan plan.json --shards-dir shards --receipt delivery.json

Verification regenerates the entire delivery from original inputs and compares
canonical documents, not just the self-reported digest. It performs native
statistical replay, not physical simulation. It fails if data, plan, binary,
space or result differs. The output file is never replaced on incomplete or
invalid inputs. Do not publish a delivery into the scanned shard directory.
Existing collector limits apply.

Preserve the original design, plan, evaluation configuration, shards, raw
solver receipts and exact runtime; this is a compact provenance record, not
a substitute for these artifacts. Hashes do not authenticate workers or
prove clinical validity. The evaluation digest is only as trustworthy as
its source and verification requires the same native CLI binary and compatible
runtime. No new solver, uncertainty estimator, scheduler or GUI is introduced.

Tests include canonical partition/retry invariance, evaluation identity
separation, rehashed tampering, fail-closed incomplete/conflicting input,
atomic CLI failure preservation and analytic native two-response
Morris/Sobol verification. Exact-head CI remains the qualification gate.
