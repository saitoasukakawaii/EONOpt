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
