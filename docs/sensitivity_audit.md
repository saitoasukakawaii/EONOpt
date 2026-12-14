# EOPT-136–138: independent sensitivity delivery audit

The audit is a second numerical implementation, not another invocation of the
native design CLI. Trust a separately supplied parameter-space file, design
manifest, collection plan and immutable response shards. Reconstruct the ordered
response table, verify all delivery/result metadata and hashes, then recompute
every index from the physical design and response values. A self-consistent
rehashed incorrect result is rejected.

- **136:** validate bounds and parameter order, exact A/B/A_B coordinate mixing
  for Jansen's design, or single-coordinate normalized lattice moves with the
  prescribed jump and complete coordinate visitation for Morris trajectories.
  Log parameters are mapped to their normalized log coordinate. Lattice
  inversion outside the stated tolerance is rejected, including unresolvable
  degenerate physical designs. This does not independently regenerate the
  original RNG or authenticate a worker.
- **137:** independently reduce binary64 input responses with Python Decimal
  arithmetic (80-digit working precision), population variance over A and B,
  Jansen first/total estimates and signed Morris elementary effects, mean
  absolute effects and sample standard deviation. Preserve finite-sample
  Sobol estimates outside [0,1]; reject zero/unrepresentable variance. Compare
  variance with relative tolerance 5e-8 and vectors with relative tolerance
  5e-8 plus 2e-10 times a dimensionless or response-unit effect scale. The
  normalized grid tolerance is 5e-9. Fail closed for disagreement, including
  difficult offset/conditioning cases.
- **138:** atomic, identity-bound audit receipt. No solver, scheduler, native
  CLI call, physical model evaluation or change to an existing delivery.
  Do not confuse statistical arithmetic verification with sampling convergence,
  input distribution suitability, model validity or clinical validation.

```sh
python tools/sensitivity_audit.py --space space.txt --manifest manifest.json \
  --plan plan.json --shards-dir shards --receipt delivery.json --output audit.json
```

Use trusted inputs and a separate output directory. A failure leaves any prior
output intact. Explicit `--shard` options are also supported. The receipt
includes reference values, maximum scaled differences and a canonical digest.
The existing native replay and delivery schema are unchanged.

Local standalone independent core checks used analytic Sobol block values,
Morris log-coordinate and interaction effects, and invalid block rejection.
Exact source hash: 3b558b538e7d4e6d92f193f803b5bbe55262aa0a.
The integrated Python tests and native CLI regressions are registered in CTest;
exact-head CI remains required. No historical expensive simulations rerun.
