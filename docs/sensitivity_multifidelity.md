# EOPT-144–145: nested two-fidelity Sobol analysis and declared-cost allocation

Use two complete, separately audited Sobol/Jansen deliveries. The low
design contains N base pairs; the high design contains m <= N pairs.
Require the exact same space, parameter order, native CLI binary, seed,
and matched physical coordinates for all A/B/hybrid blocks. The two
evaluation digests must differ, and output names and units must match.
The caller is responsible for fidelity semantics and deterministic model
identity. This workflow does not prove that the high model is accurate.

For each named output compute direct low-full, low-matched, and
high-observed estimates. Define V as the population variance over A and
B, D_Aj = mean((Y_A-Y_ABj)^2)/2 and D_Bj similarly using B.
For each of these quantities q use the fixed unit-coefficient
difference estimator q_hat = q_H,m + q_L,N - q_L,m. The corrected
Jansen first and total indices are 1-D_Bj_hat/V_hat and D_Aj_hat/V_hat.
Preserve finite-sample estimates outside [0,1]. If corrected variance
is nonpositive, squared-difference moments are negative, or statistics
are unrepresentable, return an explicit unavailable reason rather than
clip or substitute them. Actual high estimates remain separate.
When m=N the correction vanishes in exact arithmetic. For a pure
additive fidelity offset, the variance and Jansen moments are invariant.
Report paired response signed bias, RMS and maximum absolute discrepancy;
these aggregate physical rows, not independent sample-size claims.

The correction is an exploratory finite-sample moment-difference
estimate. Neither variance nor ratios are asserted unbiased. A unit
coefficient can increase error, and no confidence interval, optimal
coefficient, calibrated surrogate, or accuracy/convergence guarantee
is provided. This stage supports Sobol only, not Morris multifidelity.

The explicit high-fidelity additional-row and integer declared-cost
budgets limit new *whole* blocks to those already present in the low
design. With d parameters the block has d+2 rows. The budget output is
the maximum affordable count, not a statistical stopping decision or
a measured cost. It does not execute growth or scheduling. To extend
the high campaign, use the existing EOPT-142–143 extension command
with its own high evaluation identity and the approved count.

    python tools/sensitivity_fidelity_report.py --space space.txt \
      --low-manifest low/manifest.json --low-plan low/plan.json \
      --low-receipt low/delivery.json --low-shards-dir low/shards \
      --high-manifest high/manifest.json --high-plan high/plan.json \
      --high-receipt high/delivery.json --high-shards-dir high/shards \
      --max-new-rows 400 --cost-per-high-row 10 --cost-budget 3000 \
      --output fidelity.json

The canonical receipt binds both design, collection, evaluation,
response, delivery and audit digests and the pairing-map digest.
No solver, scheduler or native CLI is called during reporting. No
predicted high-fidelity row is generated. Input or output aliases,
incomplete/conflicting shards, invalid pairing and changed statistics
are rejected; output publication is atomic and outside the shard scan.
Five standalone Python core tests passed locally, with exact source
blob 95c0cb33d72d658b3ce31b380c5722ff40f630c9 and test blob
11bcd74442099cfa21ed91434c8cccd66175c033. Integrated and native tests
remain subject to CI. No historical heavy cases rerun.
