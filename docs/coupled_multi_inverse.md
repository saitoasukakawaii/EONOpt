# EOPT-159A/B — native coupled two-parameter inverse

New synthetic case; the earlier single-resistance fixture remains archived.
Use the pinned EONCardioCoupling, EONCardio0D and EONCardio1D source
revisions of 157A. Independently vary inlet and outlet resistances in
the native artery graph. Truth [0.14,0.26], initial [0.10,0.20],
bounds [0.07,0.23] and [0.12,0.38] mmHg*s/mL. Gaussian prior SD 1
in each physical coordinate. Two training pressure pairs (80,70) and
(84,69) mmHg and a held-out pair (82,71). At 0.004 and 0.012 seconds
sample pressure and axial flow at the first and last of 20 native FV
cells; scales 2 Pa and 2e-8 m^3/s. No measured patient data.

Predeclared gates: absolute parameter errors <=0.003, independent
stationarity, training-only data rank two, both data objectives reduced
to <=5% of their initial values, normalized callback reservation 134
plus three separately counted synthetic truth launches. Raw native
ledger, exchanges, interface and field conservation audit for every
unique evaluation, independent endpoint observations and training
finite-difference columns reconstructed from raw CSV, 2-column data
Jacobian condition <1e5 and independent analytic 2x2 prior-augmented
physical covariance comparison. Held-out data are not used for fitting
or covariance. The native worker uses full forward trajectory finite
differences through the existing inverse controller, not a coupled
adjoint. UQ is local Gaussian, not a clinical confidence statement.

The separate Linux CI builds and runs this new case and archives raw
native evidence, audit, plan, task and workflow. Do not infer passing
results until the exact-head job passes. Historical single-parameter
case is not explicitly rerun by this new job.
