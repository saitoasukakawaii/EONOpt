# EOPT-155B — trusted local inverse task controller

This optional installed workbench wraps the existing schema-1
inverse_problem.py execution and audit_inverse.py receipt audit. It is a
synchronous CLI for a trusted local GUI/controller, not a network API,
untrusted executable-spec intake, process scheduler, background worker
or general native-periodic inverse front end. The existing external
model inverse uses full forward trajectory finite differences.

    python inverse_task.py prepare --problem problem.json --root job
    python inverse_task.py run --root job
    python inverse_task.py status --root job
    python inverse_task.py verify --root job

Prepare requires a new directory with an existing parent. It preflights
all existing trusted solver specifications through the workbench and
runner without launching a solver. It freezes problem/spec hashes,
effective static evaluation identities (including the runner's declared
program, input and environment hashes), and seven local controller
module source hashes. Parameters, experiment role/response layout and
optimization controls are exposed in a versioned task manifest. Commands
and raw environment values are not copied into the manifest. Keep the
original immutable configuration and declared runtime material available
at their original paths; this is not a portable bundle or a sandbox.

The declared per-attempt successful callback bound is
(training residual budget + 2 + 2*parameter_count)*training_count
+ 2*holdout_count. It includes the existing initial/final and sensitivity
audit calls outside the optimizer budget; cache hits are callbacks too.
The completed report is checked against this bound. It is not a cumulative
limit across explicit retries, a wall-time estimate, or an independent
instrumentation of failed process attempts.

The controller publishes canonical JSON task/state files atomically.
Phases: prepared, running, execution_failed, audit_failed, audited.
Status derives locked, interrupted, or evidence_changed when applicable.
A lock means the controller may be active or interrupted; it is not
a liveness check. Do not steal or automatically clear locks. A killed
process may require manual inspection of both task.lock and the inner
run/controller.lock before recovery. Do not operate directly on the
inner run directory concurrently. The filesystem and specifications
are trusted and all controllers must cooperate.

Run is synchronous and rechecks the task identity before dispatch and
after execution. The state is not audited until the independent
receipt audit finishes, the report matches the frozen identity and
the receipt/callback budget and diagnostics pass. Audited does not
mean converged: termination_reason and the independent projected
gradient separately determine the stationary flag. No clinical
qualification or proof of global identifiability is made.

Use run --retry only after an explicit failure or interrupted attempt.
It replays the bounded workbench from its original start and reuses the
existing deterministic successful evaluation cache; it does not restore
a live optimizer iteration. A changed task must use a new root. Running
an already audited task does not dispatch a model or modify evidence.

Status is a quick read-only check of state digest and archived report
and audit file hashes, not a fresh numerical audit of every raw receipt
or current runtime. Verify rechecks the frozen inputs/runtime and
recomputes the independent receipt audit, and checks the derived
completion fields and both report hashes. It never calls a model.
The unsigned local digests are integrity checks, not authentication.
Attempt counts and reported solver call counts are not independently
instrumented. No automatic cancellation, job scheduling, remote access,
or graphical frontend is included.

Local Python state-machine regression: 7/7 unittest methods passed using
explicit injected execution and audit callbacks, including explicit retry,
interruption, no completed replay, identity drift, separate nonstationary
audit, callback limit and rehashed summary rejection. Source/test blobs:
33f9bd1bf5e71c90994c24591b4080f5340efad8 /
6fca202be1ed0613a5f4750b1b7256f1536b05d2.
The actual external linear model and receipt verification integration
tests are registered separately in CTest, along with installed help smoke
testing. Complete local clone was blocked by DNS; current-head CI is
required. No historical physical cases rerun.
