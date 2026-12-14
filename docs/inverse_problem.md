# EOPT-101–108 inverse problem workbench

The new CLI operates on **trusted local** solver specifications. It is not a network service and must not accept executable specifications from untrusted users. It reuses `eonopt_run.py` for deterministic hashed evaluation receipts, and refuses changing model material or concurrent controllers.

## Configuration

A version 1 JSON problem has exactly four top-level keys: `schema`, `parameters`, `experiments`, `options`. For example:

```json
{
  "schema": 1,
  "parameters": [
    {"name": "R0D", "lower": 0.7, "upper": 1.4, "initial": 1.0, "prior_mean": 1.0, "prior_sd": 10.0}
  ],
  "experiments": [
    {"name": "train", "role": "train", "spec": "train.json", "observed": [0.3], "sigma": [0.01]},
    {"name": "holdout", "role": "holdout", "spec": "holdout.json", "observed": [0.34], "sigma": [0.01]}
  ],
  "options": {"budget": 65, "iterations": 8, "fd_step": 0.001, "gradient_tolerance": 0.000001}
}
```

This is a schema illustration, not an executable native case. Each spec follows the existing runner contract and declares the same ordered parameters, responses, immutable physical model identity and deterministic command. Observation values and strictly positive standard deviations must follow its response order. Training and holdout must have distinct model specification paths and distinct declared configuration/data identity. It is the caller's responsibility to supply genuinely independent experiments, physical units, appropriate covariance/scales and scientifically meaningful priors.

```sh
python3 tools/inverse_problem.py validate problem.json
python3 tools/inverse_problem.py run problem.json --root results/inverse
python3 tools/inverse_problem.py view results/inverse/inverse_report.json results/inverse/view.html
```

The run writes hashed evaluation receipts, progress, inverse report and static HTML. Restarting the command replays the bounded optimizer from its starting point and reuses exact deterministic receipts; it does not restore an optimizer's live Krylov history. The declared optimization budget counts residual evaluations, each containing all training experiments. Separate initial/final and sensitivity audits are reported. The posterior uses a small physical-coordinate weighted Jacobian from bounded finite differences of complete trajectories, plus the supplied diagonal prior precision. It is an unconstrained local Gaussian approximation; not a constrained or nonlinear posterior. The HTML viewer is read-only and has no executable commands or connection to the existing Cardio GUI.

## Preplanned Slurm evaluation campaigns

Prepare a bounded candidate matrix in `points.json`. With a deterministic solver spec whose launcher is exactly `["/path/to/srun","--nodes=2","--ntasks=8","--ntasks-per-node=4"]`:

```sh
python3 tools/inverse_problem.py campaign-init problem.json train points.json --root results/train-campaign --workers 2 --ranks 8 --nodes 2 --tasks-per-node 4 --memory-mb 4096 --partition compute
python3 tools/slurm_campaign.py submit results/train-campaign
python3 tools/slurm_campaign.py status results/train-campaign
python3 tools/slurm_campaign.py retry results/train-campaign
```

The resource profile is frozen in the campaign manifest; the existing submission-intent and successful-row reuse safeguards remain. Use the actual site partition, memory and launcher configuration. This is scheduling of independent, preplanned solver evaluations, **not** automatic distributed adaptive optimization. Existing campaigns with a changed controller hash must be recreated intentionally. No institutional multi-node runtime has been exercised.

## Native three-domain fixture

`integrations/multiscale_inverse` links the native 0D, 1D and EONSim external-pressure FSI adapters from explicitly pinned revisions and the exact matching overlays in EONCardioCoupling. The independent material-adjoint development line is tested separately, never patched with an incompatible external-window overlay. The synthetic passive ring uses three bounded factors for 0D resistance, 1D modulus and scalar 3D modulus. Each evaluation starts from its own initial state. Four macro windows return nine observations each (three SI junction pressures, four signed inward port volumes, two storage changes), with domain and junction mass and FSI pressure-work gates. Candidate-local scratch checkpoints are deleted only after the evaluation and its observation receipt are complete; the raw response and ledger are retained on the execution host.

The CI fixture `tools/native_multiscale_inverse.py` generates synthetic targets, fits one pressure head, predicts another held-out head, and requires parameter error, data objective reduction and posterior inverse residual gates. It is a partitioned three-domain forward calibration, not a monolithic coupled adjoint, patient-specific model, literature reproduction or a production multi-node inverse. Current-head native execution and aggregate CI are required before release.

## Installation and reusable derivative provider

`cmake --install build --prefix <prefix>` installs the standard-library
Python workbench in `<prefix>/share/eonopt/tools` (or the configured
`CMAKE_INSTALL_DATADIR`). Disable via `-DEONOPT_INSTALL_PYTHON_TOOLS=OFF`.
Python 3.10+ and the explicitly configured solver executables are required;
installation does not install native external solvers or a Slurm cluster.
Invoke the installed sibling scripts with Python; relocation does not require
the source tree or PYTHONPATH.

`calibration.calibrate` also accepts a trusted Python callable
`jacobian(physical_parameters, accepted_residual)` returning one
physical-coordinate column per control. Supply a separate positive
`jacobian_budget`; the ordinary residual budget remains independent.
The provider must count its underlying evaluations. Internal parameter scaling,
actual objective reduction and projected-gradient checks are unchanged.
`replay_sensitivity.columns_from_replay` builds this reduced observation
Jacobian from a caller-supplied fixed-pressure trajectory evaluator. The
native test driver `tools/native_interface_optimizer.py` uses it for a complete
three-domain Gauss–Newton fit with independent terminal full-coupled FD
stationarity and posterior audits. It uses numerical partials, not a
full-field coupled adjoint. It may require more evaluations than direct FD
for three controls; no speedup is claimed. The general JSON CLI remains
a full-trajectory FD method by default.

### GUI bounded inverse diagnostics

`calibrate_pattern` provides derivative-free coordinate pattern search with the same bounded residual callback contract and explicit evaluation budget; its `step_tolerance` reason is a mesh-size criterion, not a gradient stationarity certificate. `inverse_diagnostics` accepts measurement-weighted Jacobian columns in interval-normalized coordinates, physical interval widths and optional physical Gaussian prior standard deviations. It reports data Fisher information, a scaled one-sided Jacobi SVD/rank, augmented rank and, only when auditable, a physical-coordinate local Gaussian covariance. Rank-deficient or ill-conditioned inversions are not silently regularized. Bounds are not represented by the local Gaussian, and no nonlinear posterior or global identifiability is claimed.
