# EOPT-158C — physical MAP and local information

The new fit_physical_map API combines the training-only residual with one
independent Gaussian prior per selected global physical parameter. A
missing prior contributes zero; priors are never counted as model
callbacks, data rank or held-out observations.

For normalized coordinate z, physical parameter x(z), mean m and
standard deviation s, the added residual is (x-m)/s and its derivative
is (dx/dz)/s. The Gauss-Newton action uses the squared diagonal derivative,
not the exact nonconvex transformed posterior Hessian. The prior is
applied only once even when a parameter appears in multiple experiments.
The accepted training snapshot supplies the data Jacobian to the existing
QR information diagnostic, with separate augmented rank, and local
delta-method physical covariance. No extra model dispatch for UQ.
Active bounds, rank deficiency, numerical failures and nonstationarity
withhold covariance. This is a local Gaussian approximation, not a
truncated, nonlinear posterior or global identifiability guarantee.

The JSON driver accepts paired optional prior_mean/prior_sd in the
parameter's declared global unit. training_objective is data-only;
map_objective includes the prior. It emits raw weighted residuals,
normalized Jacobian, prior residual and derivative, ranks and covariance.
These are solver-reported evidence until independently checked.
The new sample-training operation evaluates the initial parameter
vector once on the training models, excluding priors and holdout.
Registered C++ regression uses a known two-parameter analytic physical
MAP and physical covariance with mixed log/linear scaling, callback
accounting and invalid-prior/nonstationary gates. Native JSON test
also covers prior and training-only sampling. Exact-head tests pending.

## EOPT-158C qualification repair: finite-precision MAP polishing

PR #34's native prior fixture failed at its nonzero MAP minimum with
radius_limit. Archived evidence: run 49278002882, artifact 16747524581.
The final normalized projected gradient was 1.0863282327022716e-6,
objective 1.4473948388643931, Gauss-Newton curvature 4011.527700632895.
The predicted reduction (~1.47e-16) is below one binary64 ulp (~2.22e-16).
An independent 60-digit affine BE recurrence gives R=2.1308994364044705
mmHg*s/mL and true objective reduction ~1.46e-16 from the archived point.

The ordinary trust-region acceptance remains the default. Smooth
physical MAP explicitly enables roundoff polishing: only for a positive
predicted reduction, a step of norm <= sqrt(eps)*max(1,norm(z)), predicted
and absolute reported objective differences <=128*eps*max(1,abs(f),abs(ftrial)),
and a trial projected gradient <= one quarter of the current value. The
exceptional acceptance neither enlarges the radius nor certifies actual
descent. The original requested first-order KKT tolerance, callback,
action and iteration limits remain unchanged. The JSON result counts
exceptional acceptances separately. Independent tests include equal and
one-ulp-uphill rounded objectives, rejection of material uphill steps or
unimproved gradients, and budget preservation. Native CI is still required.
