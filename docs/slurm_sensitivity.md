# Slurm sensitivity execution (EOPT-131–132)

The sensitivity wrapper uses the existing durable slurm_campaign.py
controller and eonopt_run.py external solver protocol. It does not introduce
a second scheduler ledger or change native Sobol/Morris kernels.

Create design.json, plan.json and a deterministic spec.json as described in
local_sensitivity.md. The plan must use the evaluation digest calculated by
local_sensitivity.py identity. Use shared, trusted absolute paths, and the
same declared effective runtime on the login and compute nodes: executable,
declared input/identity files, inherited environment hash, command/launcher,
thread count and solver identity. A node with a different effective request
is rejected before running and checked again after the solver returns.
Absolute paths and environment values must be stable across the nodes; this
is intentionally conservative and is not a portable environment resolver.

Create a separate directory for accepted response shards, then initialize one
campaign per fixed interval (zero based):

    python tools/slurm_sensitivity.py init --root campaign-0 --manifest design.json --plan plan.json --spec spec.json --shards-dir shards --batch-size 128 --batch-index 0 --workers 4 --ranks 1 --walltime 01:00:00

Only missing native rows at the initial snapshot are selected. Identical
deterministic requests share a single array task; a frozen mapping connects
each task index and effective request digest to its original row IDs.
Maximum 1000 unique requests per campaign; choose workers between 1 and the
number of unique tasks. Empty intervals create no campaign. Site array and
resource limits may be stricter. Optional explicit --nodes, --tasks-per-node,
--memory-mb and --partition reuse existing allocation validation. For
multi-node jobs the spec launcher must match the existing balanced srun
contract. No automatic MPI placement or scaling claim.

    python tools/slurm_sensitivity.py submit --root campaign-0 --manifest design.json --plan plan.json
    python tools/slurm_sensitivity.py status --root campaign-0 --manifest design.json --plan plan.json
    python tools/slurm_sensitivity.py harvest --root campaign-0 --manifest design.json --plan plan.json --shards-dir shards

Submit is an explicit action that uses the durable submission intent. Status
uses sacct and maps indices to native row IDs. Harvest works offline using
verified worker receipts, matching frozen request digests, raw file hashes
and response dimensions. It validates conflicts against all previously
accepted shards before publishing only new rows. Partial harvest is
restartable and idempotent; existing accepted outputs are not overwritten.
No scheduler calls or physical solves occur in harvest. The completion flag
is for that campaign, not the full design. Use collect_design_responses.py
status/collect and design_receipts.py replay for full analysis.

If a worker failed, inspect the attempt logs and explicitly select terminal
scheduler states to retry:

    python tools/slurm_sensitivity.py retry --root campaign-0 --manifest design.json --plan plan.json --state FAILED --state NODE_FAIL

Retry does not submit verified, running, pending, locked, unknown or
unsubmitted rows. COMPLETED without a verified receipt is selectable only
explicitly. TIMEOUT/OOM may require a different resource profile, which is
not changed by retry; create a new campaign after checking old jobs and
harvesting completed work if necessary. No automatic retry loops.
If sbatch outcome is uncertain, reconcile the existing submission intent
using the existing scheduler-backed reconcile command before any resubmission:

    python tools/slurm_sensitivity.py reconcile --root campaign-0 --manifest design.json --plan plan.json --intent INTENT --job-id JOB_ID

Use only the wrapper for sensitivity campaign dispatch and harvest. Do not
run concurrent independent dispatchers for the same native interval, mix
other writers into a shard directory, mutate accepted files or manually
steal locks. The frozen mapping is an initial snapshot, not a global lease.
An interrupted initialization lacking binding.json is not resumable by the
wrapper. Inspect it before manual recovery. Atomic publication requires
hard-link support. Raw attempts and scheduler receipts remain on the compute
server. The changed slurm_campaign.py source hash intentionally invalidates
older in-flight campaign manifests under the new version; keep their exact
old runtime until they finish and do not edit their material fingerprints.

Tests cover manufactured real worker subprocesses and simulated scheduler
responses, duplicate-point mapping, partial harvest, selective retry,
runtime mismatch, tampered raw receipts and ambiguous submission.
Actual target-cluster execution and performance are separate gates.

## EOPT-162B1 — preview and approve an array submission

For a new campaign, preview the initial selection without calling sbatch.

    python tools/slurm_sensitivity.py preview --root campaign-0 --manifest design.json --plan plan.json --max-task-attempts 150

Review the allocation, scheduler states, selected indices and native row IDs.
If eligible, pass the reviewed preview_sha256 as TOKEN.

    python tools/slurm_sensitivity.py dispatch-approved --root campaign-0 --manifest design.json --plan plan.json --max-task-attempts 150 --preview-sha256 TOKEN

For a retry, add the same explicit terminal filters (for example
`--state FAILED --state NODE_FAIL`) to both commands. Each array index
costs one attempt per submission, even if it covers multiple native rows.
The total includes prior submissions in this campaign. An unresolved
intent blocks dispatch until reconciliation. The operator supplies the
limit on each preview. It is not a cluster quota. Legacy submit/retry
remain unguarded, so use only the approved path for a budgeted workflow.

The controller checks the actual selection under its lock before recording
an intent. A changed snapshot, empty selection or exceeded limit requires
a fresh review. A preview digest checks freshness, not user identity.
Slurm and workers can still change state after the snapshot. Keep the
original controller for existing campaigns because its file hash is frozen.
