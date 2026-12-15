# EOPT-161A — unified local GUI optimization task protocol

The installed gui_task.py is an adapter over the existing inverse_task,
gui_inverse_plan and native_periodic_task controllers. It is not another
optimizer. A trusted operator provisions one descriptor per task, for example:

    {"schema":"eonopt.gui-task-descriptor.v1","kind":"inverse-task",
     "task_id":"approved-coupled","root":"/absolute/job",
     "approval_sha256":"APPROVED_PLAN_SHA256","max_total_model_callbacks":92,
     "config":"/absolute/config.json","request":"/absolute/plan-request.json",
     "problem":"/absolute/problem.json"}

For kind native-periodic, omit config/problem and provide request, runner,
timeout_seconds instead. Approval is the native preview task_sha256; the cap
must equal the declared training_budget + holdout_budget. Use existing
planner or native preview to obtain the approval before registering a task.

    python gui_task.py capabilities
    python gui_task.py status --descriptor /absolute/approved-task.json
    python gui_task.py action --descriptor /absolute/approved-task.json --action prepare --expected-status-sha256 STATUS_DIGEST

Status returns one sealed schema with task identity, observed phase,
attempt, conservative reservation, stationarity (only when audited),
termination reason, and allowed actions. Actions require the last exact
status digest and recheck it under a per-root adapter lock. Prepare is
explicit; run is allowed only from prepared state; external retry is
explicit only for failed execution/interruption with sufficient budget.
Native tasks cannot retry in the same root. Audit-only recovery does
not consume another reservation. Verify and view recompute existing
independent audits with no new forward dispatch. View returns the
existing lossless GUI envelope and the result's own digest. Audited does
not necessarily mean stationary, and quick status is not independent
numerical verification. No model commands or paths are returned in status.

Descriptor paths are trusted local inputs; an HTTP front end must map
registered IDs to operator-provisioned descriptors and must not accept
a descriptor path or uploaded executable specification from the browser.
Use the same shared solver slot as other local jobs. Adapter locks
serialize cooperating adapters, not other directly invoked backend
controllers. Do not run direct controllers concurrently on the same
root, mutate registered inputs while running, or automatically remove
stale locks. Existing underlying controller locks and runtime checks
remain authoritative. Synchronous commands, no cancellation, no remote
scheduler and no actual GUI frontend in this change. The frontend should
refresh status after an error and never infer success from submission.
Archived tasks whose original inputs are unavailable use the existing
read-only archived providers, not this active-task interface.

Tests cover an actual small manufactured external inverse (including
explicit retry), injected native execution with real algebraic auditing,
stale approvals, locks, single-attempt budgets, audit-only recovery and
tamper detection. Registered CTest and installed tool smoke require
current-head CI. No new historical physical calculation is required.

The existing native periodic MAP integration is also routed through
prepare/run/verify/view of the adapter, with parity against the ordinary
GUI envelope and the unchanged numerical KKT/physical oracle gates. The
original archived evidence layout is preserved; the operator descriptor
is not part of portable archives. No extra fit is added by this test.

## EOPT-162A2 — persistent local sensitivity through the same GUI adapter

A third kind, local-sensitivity, uses a trusted descriptor:

    {"schema":"eonopt.gui-task-descriptor.v1","kind":"local-sensitivity",
     "task_id":"study","root":"/absolute/study",
     "config":"/absolute/sensitivity-config.json",
     "approval_sha256":"APPROVED_SENSITIVITY_TASK_SHA256","max_total_row_requests":10000}

The ID and cap must match the sensitivity configuration. Approval is the
task_sha256 from sensitivity_task.py preview. Do not supply the inverse
max_total_model_callbacks field. Status carries budget.unit=row_requests,
progress (method, expected/accepted/missing rows, pending batch indices
and digests), and the underlying status digest. The separate inverse
budget contract remains unchanged; capabilities identifies its units.
Sensitivity stationarity and termination_reason are null, not optimizer
convergence claims. Use the common status/action CLI, with explicit
--batch-index INDEX for run-batch only. Prepare never launches a physical
worker. Partial failure returns a batch_report; refresh and explicitly
select an eligible missing interval, never auto-retry. Once complete,
finalize returns the existing independently audited sensitivity view.
Verify/view do not dispatch physical workers. Both adapter and backend
status tokens must match; original source/config/approval and reservation
remain bound. Read-only actions must preserve campaign state and budget.
A real manufactured local worker and native Morris design exercise the
same GUI path, including failure, retry, stale actions, budget and
zero-dispatch finalization/verification in the persistent task CTest.
This is a backend protocol, not actual browser wiring or Slurm support.

## EOPT-162B2 — Slurm sensitivity tasks

Initialize one interval with slurm_sensitivity.py init as documented in
slurm_sensitivity.md. Register the existing campaign on the login host
using a descriptor outside the campaign and shard directories.

    {"schema":"eonopt.gui-task-descriptor.v1","kind":"slurm-sensitivity",
     "task_id":"study-0","root":"/shared/campaign-0",
     "manifest":"/shared/design.json","plan":"/shared/plan.json",
     "shards_dir":"/shared/shards","max_task_attempts":150,
     "retry_states":["FAILED","NODE_FAIL"],
     "approval_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}

Run the following command and review the frozen campaign, allocation,
attempt cap and retry filters. Replace the placeholder with the returned
approval_sha256. An empty retry_states list disables retries.

    python gui_task.py slurm-approval --descriptor /shared/task.json
    python gui_task.py status --descriptor /shared/task.json
    python gui_task.py action --descriptor /shared/task.json --action submit --expected-status-sha256 STATUS_DIGEST

Review preview.tasks and budget before each submit or retry. Always use
allowed_actions and the latest status_sha256. A retry selects all eligible
indices matching the approved states. One attempted array index consumes
one reservation even when it maps to multiple design rows. An existing
accepted row blocks the whole proposed selection. Use a fresh interval
for remaining work. Keep one writer per campaign and collection.

Poll status for jobs and progress.tasks. Slurm runs asynchronously.
If refresh_required is true, retain scheduler_report and refresh status
when accounting recovers. Never resubmit on a missing reply. For a single
pending intent, identify its job in Slurm and use the action below.
The controller verifies the job name and array membership through sacct.

    python gui_task.py action --descriptor /shared/task.json --action reconcile --job-id 12345 --expected-status-sha256 STATUS_DIGEST

Use action harvest to import verified receipts, including partial results.
Repeated harvest checks conflicts and publishes only missing rows. The
verified phase refers to this interval. Check progress.collection_complete
separately and use the sensitivity delivery and audit workflow for statistics.
The GUI adapter requires trusted local inputs and scheduler access. It
does not run a background polling service or submit automatically.
