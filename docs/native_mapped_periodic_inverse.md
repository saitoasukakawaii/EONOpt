# EOPT-158A — unit-aware native periodic joint driver

The programmatic C++ API accepts caller-constructed smooth, fixed-phase
native Models, per-experiment local parameter labels, global column
indices, and finite positive multiplicative factors from global physical
units to native physical units. The prior two-member ParameterBinding
initializer retains the default factor 1.

The exact native Jacobian is pulled back by multiplying each column by
its global-to-local factor. ScaledJointProblem applies the linear/log
coordinate Jacobian afterward, once. The same pullback is used for
prospective experiment Jacobians. No additional shooting calls occur
for these transformations. Invalid dimensions, order, duplicate global
columns, nonpositive factors and nonrepresentable conversions fail.

fit_periodic_models accepts arbitrary supported native Models via typed
C++ objects, requires at least one holdout and explicit training and
holdout callback budgets before dispatch, performs the training-only fit,
then evaluates one complete holdout batch at the returned point. The
holdout result does not certify optimizer stationarity. No JSON parser,
GUI submission, arbitrary hybrid events, prior residuals or full-field
coupled adjoint are claimed. Factor correctness remains a caller
responsibility; the declarative Python compiler is not automatically
connected to this API.

New manufactured case: two distinct smooth RC training circuits,
a different held-out circuit, two global parameters (resistance in
Pa*s/m^3 with log scaling, source pressure in kPa with linear scaling).
The second and held-out local parameter layouts are reversed. A separate
scalar backward Euler affine-period oracle generates targets and checks
the held-out normalized Jacobian by finite differences. Require recovery,
stationarity, isolated holdout count and a bounded training fit. Native
CI is required; no result is claimed for that test until it runs.

The independent standard-library C++17 unit map and its finite
difference/negative/overflow/underflow regression passed locally with
strict GCC warnings. Tested Git blobs:
bb6d3b1d0bf92a4664d6a31fd934442cc4c9b075 /
9599243eefaec5b97a37845ad739de59429c5693.
No historical physical simulations were locally rerun.
