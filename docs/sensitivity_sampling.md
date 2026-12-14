# EOPT-139–141 — offline sensitivity sampling diagnostics

Run this optional analysis after creating a complete, trusted sensitivity
delivery. It revalidates the delivery using EOPT-136–138 and verifies that
its own full-design estimate agrees with the independent audit. No native
CLI, external solver, scheduler or new model evaluation is invoked.

- **139 — Bootstrap:** draw entire Sobol base-row pairs (A, B and every A_B
  hybrid) or complete Morris trajectories with replacement. Use the same
  sampled indices across outputs and parameter columns. Evaluate the
  Jansen first/total/population-variance statistics or Morris signed mean,
  absolute mean and sample SD on each replicate. Compute two-sided
  pointwise empirical percentile intervals, with linear Type 7 quantiles.
  The explicit SplitMix64/rejection generator has a uint64 seed and is not
  cryptographic. Decimal arithmetic uses 80-digit working precision.
- **140 — nested prefixes:** default prefixes are max(2,n//4), max(2,n//2)
  and n, sorted and deduplicated. Sobol uses matching prefixes within each
  block, not the first physical rows alone. Morris uses whole trajectories.
  Return each estimate and its maximum symmetric scaled change from the
  preceding valid adjacent prefix. For Sobol index changes the denominator
  is max(1,abs(previous),abs(current)); for response-unit metrics and
  variance use max(abs(previous),abs(current)), with zero/zero change zero.
  Invalid prefixes are reported without an estimate or change. No automatic
  convergence or stopping declaration.
- **141 — identity-bound report:** canonical JSON and SHA-256 bind the exact
  delivery, independent audit, design, collection, evaluation and responses.
  Preserve output names and units and parameter order. Atomic publication;
  reject incomplete/conflicting shards, rehashed wrong statistics, output
  aliases and publication inside the shard scan directory.

```sh
python tools/sensitivity_uncertainty.py --space space.txt --manifest manifest.json \
  --plan plan.json --shards-dir shards --receipt delivery.json \
  --replicates 400 --seed 42 --confidence 0.95 --output sampling.json
```

Specify repeatable `--prefix-count` values in strictly increasing order
ending at the full base count, or use the default. Limits: 100–2000
replicates, 0.5–0.999 confidence, at most 32 prefixes and a deterministic
12,000,000 response-cell work estimate
`(n * replicates + sum(prefix_counts)) * rows_per_base * output_count`.
Large inputs must choose an admissible budget; the tool never silently
subsamples the base design. Existing reference design limits also apply.

Every output reports valid and invalid replicate counts. A zero or
unrepresentable Sobol resample variance or an unrepresentable statistic
makes that output's intervals unavailable rather than silently conditioning
on valid draws. Other outputs remain separately reportable. Fewer than
20 base samples/trajectories gives an exploratory label; that cutoff is
only a warning heuristic, not a sufficient sample-size guarantee.
Intervals are marginal finite-sample bootstrap estimates, not simultaneous
coverage, validated distributional coverage, solver/model discrepancy,
clinical uncertainty, or proof of sampling convergence. No clamping of
finite-sample Sobol indices.

Local independent core regression: 5 tests passed (paired Sobol,
log-coordinate Morris and interaction, degeneracy/prefix, control limits,
deterministic draw sequence). Tested core blob ba2f142c089beea3c6db6b6b16e17d750c33266a;
tested core-test blob 2f5b395b21e3708e8dbc03c398291ccbddcdac1e.
The wrapper/native integration regressions are registered in CTest and
require current-head CI. No expensive physical cases rerun.
