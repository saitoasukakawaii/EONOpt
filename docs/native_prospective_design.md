# EOPT-154E — prospective native periodic experiment blocks

Build prospective weighted Jacobian blocks at the existing training fit,
with explicit local/global parameter names and indices, declared row counts,
costs and weights. Callbacks return observation-whitened physical Jacobian
columns. Transform to global normalized coordinates once, then multiply by
sqrt(experiment weight). Materialize the existing training snapshot without
invoking its callbacks. Candidate names must be distinct from training and
explicitly reserved holdout names. The caller must correctly label/exclude
holdout identities and supply a snapshot at the same point and scale.

Preflight the entire pool (128 candidates, 64 columns, 100,000 baseline/
candidate cells and explicit candidate-evaluation budget) before dispatch.
Evaluate each proposed model once; failures propagate. This budget counts
prospective model callbacks, separate from the declared experimental cost
and QR-factorization budget. Score and compute planned covariance from
frozen blocks; neither step runs a model again.

The native adapter consumes the smooth BE periodic inverse model. The
design-only fixture uses zero placeholder targets for the existing
residual interface, discards residuals and uses only the physical Jacobian.
It does not generate acquired measurements, refit parameters, execute the
selected experiment or use the holdout case in selection.

Native integration extends the existing multi-condition test at its final
training snapshot. Candidate (Ea,Rout,pressure column,cost):
(0.3,2,PA,2), (1.1,5,PB,1), (0.9,2.2,PA,1). Budget 2; three candidate
model calls, no extra training or holdout calls. Compare candidate
derivatives against two centered differences of independent affine BE
oracle. Require selection of indices 1 then 2. Independently executed
NumPy reference at (2.3,11.4,8.7) predicts baseline physical marginal SDs
[0.61596599,1.34904467,0.88180517] and planned
[0.24875310,0.58931534,0.33092431]. Planned covariance is local information
under declared observation noise and weights, not realized uncertainty or
proof of a globally optimal design.

Actual local strict GCC 14.2 C++17 core regression passed: three candidate
calls, one original training callback; selected 0 then 2, analytic planned
covariance diag(0.2,0.5). Tested budget preflight, reserved holdout name,
duplicate column, cost accounting, log/linear chain rule and scoring
without additional callbacks. Used exact parent headers and local
ParameterSpace implementation excerpt. Tested source/test blobs:
301523a3cbb4784b1f6c765c9ba6cf38d13d1e5f /
ca752e5de5dde3b43ed76365930a53be5fd667c4.
CTest registered. Native integration and full CI pending.
