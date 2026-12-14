# EOPT-154C — joint information and local covariance

This small reference diagnostic consumes an already evaluated, weighted
training Jacobian or JointLinearization. It materializes at most 64 columns
and 1,000,000 data cells for diagnosis only; it never invokes a model
callback or changes the optimizer. It uses Householder QR with recomputed
column norms and column pivoting. The relative pivot threshold (default
1e-8) estimates local numerical rank; it is not an SVD condition number
or a proof of structural or global identifiability.

Report data-only rank separately from the rank of the augmented matrix
[J; sqrt(diag(prior_precision))]. Nonnegative prior precisions are in
the declared optimizer coordinates; absence of a prior means zero.
If the augmented matrix has full numerical rank, use triangular solves
and unpermute the resulting covariance. Audit the inverse against the
original augmented rows both before and after rounding to binary64.
Default maximum entrywise absolute inverse residual is 1e-7.
Return marginal SDs and correlation, plus optional first-order
physical-coordinate covariance using a positive physical_per_unit
diagonal. A prior can regularize unidentifiable data, never change its rank.

Do not emit a covariance for a rank-deficient or numerically invalid
case, or if the caller declares an active bound. The caller is responsible
for identifying active bounds, using the intended training-only snapshot,
and specifying statistically meaningful weights, a point estimate and
prior. This is the local Gauss–Newton inverse precision approximation
(J^T J + Q)^-1, not a bounded posterior, calibrated interval, exact nonlinear
Hessian, residual-noise estimate, or proof of clinical identifiability.

Strict local GCC 14.2 C++17 tests with exact core/trust/joint header
copies passed. Data-only rank 1/2; unit diagonal prior augmented rank
2/2; analytic covariance C00=57/71, C01=-28/71, C11=15/71;
max rounded inverse error 2.6107588313450947e-15.
Shared/local 3-parameter test rank 3/3; max inverse error
6.5052130349130266e-19; diagnostics added zero model calls and no holdout.
Also test rank deficiency, pivot unpermutation, physical scale,
bound rejection, nearly dependent columns, overflow and bad prior.
Exact tested blobs 753b5e1472b6f6fcb52ecbfda20eea7c87c595b0 and
eab605bd207d0272ceb65bde3394853615c739d0.

The existing native two-training/one-holdout periodic test adds a
diagnostic at its already-evaluated final training snapshot, requires
rank 3/3 and an audited covariance, and records physical SD/covariance
in its CSV. No additional native orbit evaluations for information
diagnostics. Complete cross-platform and native CI remain required.
