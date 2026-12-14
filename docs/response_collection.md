# Resumable sensitivity response collection (EOPT-123–125)

Use the existing design_receipts.py prepare command to obtain design.json. This
collection layer never invokes a physical solver or changes native Sobol/Morris
sampling or reduction.

## Prepare an evaluation campaign

Write outputs.json as an ordered JSON array, for example:

```json
[{"name":"pressure","unit":"Pa"},{"name":"flow","unit":"m3/s"}]
```

Compute an evaluation SHA256 from your trusted evaluation configuration (solver
build, model/input hashes, extraction definition, observation window, units and
other settings that affect responses). The caller defines this configuration
and retains it; this tool binds the supplied digest but does not verify the
solver or calculate that configuration's identity.

```sh
python tools/collect_design_responses.py prepare --manifest design.json --outputs outputs.json --evaluation-sha256 YOUR_64_HEX_DIGEST --output plan.json
```

The plan binds the design, evaluation digest, and exact ordered output names
and units. Each worker should receive the plan, its assigned row IDs and the
associated physical points from the trusted design. A completed shard is:

```json
{"schema":"eonopt.response-shard.v1","collection_sha256":"PLAN_DIGEST","rows":[{"id":"ROW_ID","values":[12000.0,0.0002]}]}
```

Use a separate directory containing only complete shard JSON files. Publish
each shard via a temporary file followed by atomic rename, and do not modify
published files while collecting. Rows can arrive in arbitrary order and
different shards may overlap. Retries with identical canonical JSON value
vectors are idempotent (including their numeric representation); conflicting
retries, foreign campaigns, duplicate rows within a shard, unknown IDs,
schema/width errors and nonfinite responses fail closed. No averaging or
last-writer-wins is performed. Treat a conflict as a worker/provenance failure.

## Inspect and collect

```sh
python tools/collect_design_responses.py status --manifest design.json --plan plan.json --shards-dir shards
python tools/collect_design_responses.py collect --manifest design.json --plan plan.json --shards-dir shards --output responses.json
python tools/design_receipts.py replay --cli ./build/eonopt_cli --space space.txt --manifest design.json --responses responses.json --output sensitivity.json
```

Alternatively use repeated --shard FILE options. The status JSON contains the
expected and received unique counts, identical retry row count and missing row
IDs in native order. Repeated inspection of persisted shards is restartable
without running any solver; it scans the shards afresh, not a database or a
live scheduler. When complete, status also reports the canonical response
digest. Collect publishes a standard eonopt.responses.v1 table in native
order only when all rows pass validation, leaving an existing output untouched
on errors. Keep the trusted design, plan, configuration, shards and status
alongside the final response and sensitivity result for provenance: the
legacy response schema does not carry the evaluation campaign digest.

Limits: 64 MiB individual JSON, 256 MiB aggregate shard bytes, 100,000 shard
files, one million unique response cells, eight million total response cells
including retries. Output names and units cannot have surrounding whitespace.
The collection checks internal manifest identities; native replay additionally
regenerates the design from the identical CLI binary and parameter space.
Digests are not signatures or evidence of worker correctness, and concurrent
file mutation, authenticated workers, automatic resubmission, scheduler
integration and clinical qualification are outside this stage.

Tests registered in CTest cover partial and resumed collection, identical
and conflicting retries, invalid manifests/shards, atomic output preservation
and actual native two-output Morris/Sobol analytic replay. Full native
qualification requires current-head CI.
