# Local sensitivity execution (EOPT-129–130)

This controller reuses the external-process execution and verified deterministic
cache in eonopt_run.py. It does not replace the native sensitivity kernels,
implement a numerical solver, or submit Slurm jobs.

Use the existing design_receipts.py prepare command. Create a trusted solver
spec.json using the existing eonopt_run.py protocol (ordered parameters and
response names, deterministic=true, identity, command, staged input files,
environment and optional launcher). The command writes responses.json with
{"responses":[...]} in its isolated attempt directory. Declare all solver
scripts, libraries, model inputs and configuration that affect the results in
inputs/identity_files or the existing explicit identity fields. Use absolute
paths for source files and programs. This is trusted local execution of the
configured command, not a sandbox.

Derive the collection evaluation identity:

    python tools/local_sensitivity.py identity --manifest design.json --spec spec.json

Use the returned evaluation_sha256 in collect_design_responses.py prepare
along with the exact ordered output names and units. The digest binds the
existing runner source, effective command/launcher and executable hashes,
declared identity, staged file hashes, identity file hashes, environment hash,
timeout and response names. It excludes only the sampled parameters. External
dependencies not declared in the spec and mutable system state are not
automatically discovered. The plan separately binds output units; the
configured solver remains responsible for producing those units.

Create a dedicated shards directory, then execute a zero-based fixed interval:

    python tools/local_sensitivity.py execute --manifest design.json --plan plan.json --spec spec.json --root cache --shards-dir shards --batch-size 128 --batch-index 0 --workers 4

Use the same batch size throughout the campaign. The controller verifies the
existing shards before launching work. Accepted rows are excluded, and
identical deterministic requests within the interval share one evaluation.
The existing external process runner manages isolated attempts, per-key locks,
timeouts and verified cache receipts. A bounded thread pool orchestrates
independent external solver processes, not parallel in-process solver calls.
The worker count is 1–64; account separately for per-solver threads/ranks.
Each successful unique request publishes an immutable shard immediately,
after checking its identity and response dimension. There is no full-design
rehash for each publication. Shard counts/bytes are bounded.

The JSON status reports accepted rows, unique requests, accepted cache hits,
accepted new requests and failed row IDs in native order, with coarse error
kind and solve/publish phase. Exit 0 means this interval is complete, exit 2
means some rows failed, exit 1 means controller setup failed. Raw attempt
logs/receipts are retained by eonopt_run.py. After inspecting failures, rerun
the same interval: already accepted rows are skipped, and completed cached
requests can be reused. This does not impose automatic retry policy or claim
that all classified errors are retryable. The status concerns this interval,
not the full campaign; use collect_design_responses.py status/collect/replay
for overall completion and reduction.

The shard directory has a single local-controller lock. Do not run other
writers or mutate the design, plan, spec, environment or declared solver files
during execution. A crash may leave the controller lock or a per-request lock:
inspect the running processes and recover manually; no automatic lock
stealing. Atomic hard-link shard publication requires filesystem support.
No scheduler, cancellation, MPI placement or cluster performance validation
is claimed.
