# EOPT-162A1 — persistent local sensitivity campaign controller

The installed sensitivity_task.py orchestrates the existing deterministic
cache, fixed native-row intervals, immutable response shards, native
Morris/Sobol reduction and independent numerical sensitivity audit.
It does not introduce a new sensitivity estimator or execute archived
programs. The first implementation supports local workers only; Slurm
and frontend integration remain separate gates.

Use the existing design, collection-plan and deterministic solver-spec
tools first. A trusted operator supplies this configuration (absolute
paths; replace values with real inputs):

    {"schema":"eonopt.sensitivity-task-config.v1","task_id":"study",
     "cli":"/absolute/eonopt_cli","space":"/absolute/space.txt",
     "manifest":"/absolute/design.json","plan":"/absolute/plan.json",
     "spec":"/absolute/spec.json","batch_size":128,"workers":4,
     "max_total_row_requests":10000}

    python sensitivity_task.py preview --config config.json
    python sensitivity_task.py prepare --config config.json --root study --expected-task-sha256 APPROVED
    python sensitivity_task.py status --root study
    python sensitivity_task.py action --root study --action run-batch --batch-index 0 --expected-status-sha256 STATUS

Preview regenerates the native design and preflights the declared evaluation
identity; no physical-model worker is launched. Prepare freezes exact source
bytes, relevant controller hashes, batch controls, design and collection
identity, and approved conservative row-request cap in a new root. Status
includes expected/accepted/missing rows, fixed missing intervals, reserved
and remaining cap, allowed actions and a digest that includes shard bytes.
Each explicit batch action rechecks the approved status under the root lock
and effective solver identity before reserving all currently missing rows
in that interval. This upper bound covers failed and repeated requests;
actual launches may be fewer due to duplicate points/cache hits. There is
no refund. Failed batches retain successful immutable shards; retry the same
interval explicitly after inspecting errors, within the remaining budget.
A partially interrupted state never triggers automatic dispatch. Inspect
both root/task.lock and shards/.local-execution.lock before manual recovery.
No lock stealing or automatic retry. The filesystem and all controllers
are trusted/cooperative: never use other writers on the managed root.

When complete, action finalize runs the existing native statistical replay
and independent audit before publishing delivery.json and a final state.
An identical delivery can be reused if interrupted before state publication.
The verify and view actions re-audit existing responses without physical
solves; view delivers the existing sensitivity GUI envelope. Every action
requires the most recent exact status digest. Status is not a physical
audit, and Sobol/Morris finite-sample statistics do not prove convergence.
The status/result contracts omit local paths. The operator must configure
trusted descriptors locally, not accept browser-provided executable specs.

Small manufactured Morris and Sobol CTest regressions cover real local
worker processes, partial failure and conservative retry, stale status,
budget exhaustion, input drift, finalization, view parity and changed
delivery rejection. Actual target cluster, large-sample convergence and
physical coupled sensitivity qualification remain separate work.

Before starting workers the lower-level local execution lock also checks
the approved pending-batch digest; any changed membership fails before
worker dispatch and does not refund the already reserved upper bound.
If interruption occurs after the last accepted shard, explicit finalize
is available directly without retrying a model.

EOPT-162A2 exposes this same controller through gui_task.py with kind
local-sensitivity. See gui_task.md for the operator descriptor, explicit
batch-index action and common result envelope. Row reservations remain
separate from inverse model callback budgets. No additional execution
engine is introduced.
