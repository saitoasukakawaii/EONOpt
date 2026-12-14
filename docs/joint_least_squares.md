# EOPT-154A — shared and experiment-specific least squares

The optional header eonopt/joint_least_squares.hpp composes independent,
deterministic residual/Jacobian callbacks in a declared global optimizer
coordinate system. Every experiment declares its local-to-global parameter
columns, fixed residual count, positive objective weight and training or
holdout role. Columns may be shared between experiments and reordered.
All global variables must have a training binding. That is a layout check,
not an identifiability or rank certificate.

Callbacks return already observation-whitened residuals and their local
Jacobians. Experiment weight multiplies the objective (its square root
multiplies the residual and Jacobian). Explicit gathers and transpose scatters
produce Jv, J^T w, the gradient and J^T J v without assembling a dense global
Jacobian or normal matrix. Store local dense blocks; no claim of native
matrix-free PDE sensitivities. The caller must supply derivatives in the
declared coordinates, including any physical-to-scaled/log chain rule.

fit_joint uses the existing bounded trust Newton algorithm. It retains only
the current and most recent trial linearizations and never calls a model
during Hessian actions. A budget counts complete training model callback
calls (one per experiment per uncached aggregate); effective aggregate
evaluation limit is min(optimizer limit, floor(model budget/training count)).
It never launches an incomplete batch because of a too-small budget.
Exceptions from models propagate and do not create a fake objective.
No automatic recovery or retry of an actual model failure. Holdout models
are never invoked by fitting; call linearize(result.optimizer.x,
ExperimentRole::holdout) explicitly afterwards, without using holdout
results to alter the training fit.

Limits: 256 global parameters, 128 experiments, 100,000 residual rows,
1,000,000 local Jacobian cells across the declared experiments.
All callback and parameter sizes, finite values, and duplicate mappings
are checked. The snapshot assumes callbacks describe a fixed deterministic
problem. No hidden parallel execution, scheduler dispatch, or global
minimum certificate.

Local standalone strict GCC C++17 test used exact repository copies of
core.hpp (a3ebf0a95926570bd56ebaade9f1c33041239446) and
trust_newton.hpp (5da0f468a2fe7c440088fbcf4e031256c1ec267e).
Recovered shared/local parameters (2.0000000000000009, 3.0000000000000009,
-1.0000000000000002), objective 9.4663308626521417e-30, projected gradient
1.4210854715202004e-14, 10 training callback calls, zero holdout calls
during fitting. Nonlinear test handled two rejected trials and recovered
x=1 in eight callbacks. Tests also cover a hand-derived weighted gradient
and GN action, transpose identity, invalid dimensions, insufficient
whole-batch budget and propagation of a model failure.

Exact locally tested header/test blobs:
50140d5cac0b9eb5268e6784f46acf5133d56063 /
9273bb95a029077dd5e1e3d1c5d58bf9a253b999.
Registered CTest joint_least_squares. Full current-head CI pending.
This is the reusable EOPT-154A core; the actual multi-condition native
Cardio0D adapter and independently held-out physical scenarios are a
separate subsequent integration after PR #16 qualification.
