# EOPT-158B — file-driven native periodic inverse

The optional cardio_periodic build now exposes eonopt-periodic-json:

    eonopt-periodic-json validate request.json
    eonopt-periodic-json fit request.json

Both read a bounded strict JSON request; results go to stdout only.
There is no arbitrary executable, file inclusion or job submission.
Validate constructs the native initial state and checks the model,
observation layout, phase coordinate coverage and budgets, but does not
perform any periodic orbit evaluations. Fit uses the exact native
shooting and tangent/adjoint bridge with isolated holdout callbacks.
Its JSON diagnostics are solver-reported, not an independently audited
GUI delivery. Nonstationary stops are reported explicitly, not converted
to a success qualification. Errors return nonzero and no result JSON.

The exact eonopt.native-periodic-request.v1 top-level fields are schema,
parameters, experiments, options, training_budget, holdout_budget.
Global parameter rows specify name, unit, lower, upper, initial, scale
(linear/log). Experiment rows specify name, role (train/holdout), network
(embedded EONCardio0D JSON), grid_s (increasing endpoint times covering
one period), phase_coordinates (all open differential V_/Q_ coordinates),
bindings, observations, weight. Bindings specify kind (resistance or
prescribed_pressure), component and global. Observations specify kind
(initial/endpoint/interval_transport/cycle_transport), step (zero based,
zero for initial/cycle), name, native unit, target and sigma. Options
specify max_iterations, max_evaluations and gradient_tolerance.

The driver derives the global-to-native parameter conversion using the
same 133.322 Pa/mmHg convention as gui_parameters. Supported resistance
units are mmHg*s/mL, Pa*s/m^3 and mmHg*min/L; pressure units are mmHg,
Pa and kPa. Observations must already be in native units. Only smooth
open pressure/C/cosine chamber/R/RL/junction configurations are exposed;
the native solver must additionally accept the phase chart and its
invariance. No arbitrary closed-loop chart, valve events, physical priors,
arbitrary source forcing or native 0D-1D periodic driver is supported.

A separate manufactured file-driven RC test generates targets using
an independent scalar BE fixed-point recurrence, checks resistance
recovery in SI/log coordinates, stationarity, held-out objective, budget
isolation and invalid request rejection. No historical fixture was
locally rerun. Native build and test have been registered in CI; results
remain pending until the exact head is executed.

## EOPT-158F: receipt-backed sensitivity sampling

    python native_periodic_sample.py space --request request.json > space.txt
    python native_periodic_sample.py spec --request request.json --runner /path/to/eonopt-periodic-json --output spec.json

Use space.txt with design_receipts.py (Sobol or Morris) and spec.json
with local_sensitivity.py and the existing response collection/replay
workflow. Output names are training_objective, training_cost_1, ... in
training experiment order, all dimensionless. The worker replaces only
the initial parameter vector with the requested sample and evaluates
one training batch without fitting, priors or holdout calls. Exact native
request, binary, worker and effective runner identities are bound by
normal receipts. The existing native sensitivity reducer is unchanged.
Campaign row count and per-row training batch size determine the cost;
cache reuse is conditional on the existing deterministic receipt rules.
This interface does not claim that arbitrary supplied physics is correct,
or interpret cost sensitivity as parameter identifiability. Native test
executes one real sample through the external runner and verifies reuse.
