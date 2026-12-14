# Pending sensitivity task batches (EOPT-126–128)

This is an offline work-dispatch contract for the existing response collection
and native replay tools. It does not launch workers or invoke any physical solver.

Given a trusted design.json, plan.json and directory of already accepted shards:

    python tools/sensitivity_batches.py pending --manifest design.json --plan plan.json --shards-dir shards --batch-size 128 --batch-index 0 --output batch.json

Batch indices are zero-based, fixed intervals of the **original native row
order**, not offsets into the shrinking missing-row list. Keep the batch size
fixed for a campaign; use indices 0 through ceil(row_count / batch_size)-1.
Each batch exports only the uncollected rows in its original interval, with
exact parameter names, physical points, row IDs, output schema, evaluation
identity and a digest. Empty batches are valid and need no solver work.
Re-export after accepting more shards to get just the remaining work. The
snapshot is not a lease: two simultaneous dispatchers may select the same row.
Keep batch files outside the shards directory.

A worker returns a separate JSON object of the form:

    {"schema":"eonopt.batch-result.v1","batch_sha256":"BATCH_DIGEST","rows":[{"id":"ROW_ID","values":[12000.0,0.0002]}]}

Return any nonempty subset of assigned rows; order does not matter. Convert it
to a normal immutable response shard:

    python tools/sensitivity_batches.py accept --manifest design.json --plan plan.json --batch batch.json --result worker.json --output shards/worker-000.json

The acceptance step reconstructs and checks the batch against the trusted
design/plan, then rejects unassigned rows, duplicate IDs, invalid values,
wrong widths and batch identity mismatches. The accepted shard is emitted in
native interval order. Use a unique shard filename for each partial result.
Existing identical shard contents are idempotent; a different existing shard
is not overwritten. Publication uses a temporary file plus atomic hard-link
creation in the same directory; filesystems without hard-link support fail
closed. Workers and collectors must not mutate accepted files. The existing
collection step still rejects conflicting repeats across different shards.

Bounds: maximum 10,000 rows per batch; existing manifest, response and JSON
byte limits apply. Digests are integrity bindings, not signatures,
authentication or proof of a correct physical solve. No scheduler submission,
exclusive dispatch, physical solver verification or clinical claims.
