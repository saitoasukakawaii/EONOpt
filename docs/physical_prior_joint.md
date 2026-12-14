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
