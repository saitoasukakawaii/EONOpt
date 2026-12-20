# EOPT-155E — common audited GUI view envelope

This standard-library facade exposes a single versioned read-only request and
response protocol for the independently audited inverse-task, sensitivity
and (when available) joint-periodic fixture providers. Each provider retains
its own data contract, units, qualification, scope and numerical limitations.
The envelope does not reinterpret covariance, sampling intervals, residuals
or prospective experiment design as equivalent quantities.

    python gui_view.py capabilities
    python gui_view.py build --request request.json --view view.json
    python gui_view.py verify --request request.json --view view.json

Example request:

    {"schema":"eonopt.gui-view-request.v1","kind":"inverse-task","evidence":{"root":"job"}}

Kinds and exact evidence members:

- inverse-task: root, the completed external inverse task directory.
- archived-inverse: root, problem and specs (experiment-name to archived spec path map),
  for a quiescent relocated inverse task; no executable or original checkout required.
- native-periodic: root, the archived native JSON task with algebra audit.
- sensitivity: space, manifest, plan, receipt; at least one of shards
  (a list of paths) or shards_dir; optional sampling report path.
- joint-periodic: summary and rows, the original fixture CSV evidence.

Use paths relative to the request file or absolute paths. The joint provider
is intentionally optional: its separate PR must be integrated and installed
alongside the facade (or exposed via the trusted Python module search path).
Capabilities reports module discoverability, not dependency completeness,
numerical validation or production readiness. Unknown kinds, missing modules,
unexpected fields, malformed requests and invalid evidence fail closed.

Every build and verify invokes the fixed provider's actual evidence audit;
there is no arbitrary module, command or model dispatch in the request
protocol. Native/model execution, scheduler submissions and existing
artifact mutation are not part of this interface. Requests and executable
specifications are trusted local inputs, not a filesystem sandbox or an
untrusted network API. Preserve original frozen runtime inputs where the
inverse-task provider requires them; relative request paths alone do not
make an existing inverse task portable.

The response schema eonopt.gui-view.v1 contains kind, payload_schema,
qualification, the entire original provider payload (including its scope,
source digests and view_sha256), and an envelope_sha256 over all other fields.
No values are clipped, converted, flattened or silently filled. The facade
checks the provider schema and digest and preserves its result exactly.
The envelope does not include absolute request paths or an input pathname
hash. Equal audited payloads produce equal envelopes. Verification requires
the trusted original evidence and exact recomputation of the complete
canonical envelope, not simply two self-consistent hashes. Hashes are not
signatures or authentication.

Request JSON is bounded to 1 MiB and the canonical published envelope to
64 MiB, including newline. All upstream evidence and work limits also apply.
Profile HTML export checks the same 64 MiB ceiling as it encodes each
UTF-8 fragment. An oversized panel stops rendering before publication.
Output must be a new file outside the task or shard directories and must
not alias the request or explicit input files. Atomic no-clobber publication
requires a filesystem supporting hard links; build never replaces an old
view. Verify does not publish a new result. Trusted evidence should be
immutable during auditing, with cooperating controllers.

Six standalone Python contract tests passed locally with injected provider
responses, covering strict field validation, both digests, forged envelope
rejection, absent providers, relocation and no-clobber publication. Exact
tested source/test blobs: 3ce2d371de16dccca07d17515951148bff564857 /
d8dae9de4b034190ef61cf7d998d24a898b4090f. Root CTest also registers real
external inverse and sensitivity provider integration, plus a conditional
joint fixture test once that source is present. These integration tests
and relocated install smoke are pending full CI: local GitHub clone was
blocked by DNS. No historical physical simulations were rerun. No actual
graphical frontend or clinical qualification is claimed.

## EOPT-160B — relocated inverse GUI view

An archived-inverse request, relative to the relocated evidence directory:

    {"schema":"eonopt.gui-view-request.v1","kind":"archived-inverse","evidence":{"root":"job","problem":"problem.json","specs":{"train":"train.json","holdout":"holdout.json"}}}

Use the usual gui_view build/verify commands or archived_inverse_view.py.
The independent receipt auditor receives explicit relocated specification
paths but the original hashed problem bytes and recorded absolute paths
remain unchanged. The provider rechecks manifest/state, problem, specs,
report and audit, independently recomputes receipt/FD algebra, compares
rank, stationarity and numeric diagnostics, then reconstructs endpoint
predictions and the standard covariance projection. It uses the archived
completion state only after replay checks. The new payload schema and
qualification distinguish archived replay from live runtime preflight.
No executable is launched, original path resolved for execution, lock
created, or task modified. A quiescent immutable archive is required;
this is not protection against a hostile concurrent writer. Exact
view verification assumes a consistent arithmetic runtime; numeric
audit comparisons have explicit tolerances and still fail if rank or
stationarity changes. This is not a new physical or clinical validation.
The existing real manufactured task test relocates its already completed
workspace, checks projection parity, rejects changed raw evidence and
prohibits preflight or solver dispatch. CI validation is required.

Local archived-evidence replay (EOPT-160B): the real single-resistance
artifact 16746150012 and new two-resistance artifact 16747873426 were
read from fresh temporary directories. The exact new provider and
independent receipt and conservation modules were used with the required
read-only controller/projection function excerpts and GUI size constant;
this was a direct provider build test, not a complete installed facade
or repository test. Both projections matched the original parameters,
training/holdout endpoints, objectives and covariance; repeated builds
were identical; input file hashes were unchanged; swapped specs and
corrupted raw responses were rejected. The two-resistance case additionally
passed conservation replay on all 47 raw native evaluations (3 references
and 44 inverse evaluations) and the analytic 2x2 covariance/condition
comparison. No native solver was invoked in this replay. See
`docs/evidence/eopt-160b-archived-views.json` for the artifact and source
identities. Full exact-head CTest/installation/facade coverage is pending.

## EOPT-162C — sensitivity workbench for desktop clients

A client can discover sensitivity-workbench through capabilities. Create a
request referencing one or two ordinary sensitivity **request** files. Each
child resolves paths relative to its own directory. Build and verify use
the same gui_view.py commands as above and re-audit the original evidence.

    {"schema":"eonopt.gui-view-request.v1","kind":"sensitivity-workbench",
     "evidence":{"sobol":"sobol/request.json","morris":"morris/request.json"}}

Omit either key for a single method. Paired requests must have identical
parameter-space and evaluation digests, matching parameter definitions,
and the same response names, units and order. Different sample counts are
allowed. The method labels must match the designs.

The eonopt.sensitivity-workbench.v1 payload supports these displays:

- Use outputs[].methods[method].ranking for a descending importance table.
  The score is the audited reference total effect for Sobol or mean absolute
  elementary effect for Morris. Exact ties share a competition rank (1, 1, 3)
  and keep parameter order. Preserve the reported unit and raw estimates.
- Use outputs[].comparison for side-by-side parameter ranks. The absolute
  rank gap is null for one method. The two score scales are incompatible.
  Do not interpret a rank gap as a statistical significance test.
- Use series for all original statistics, including native values. With a
  child sampling report, use interval_status and sources[method].sampling
  for the pointwise percentile interval label and confidence level. Keep
  missing intervals null and surface degenerate or small-sample warnings.
- Plot prefix_history against count (paired base rows or full trajectories).
  Scores and ranks follow payload.parameters order. max_rank_shift is the
  largest absolute rank change since the previous valid adjacent prefix.
  Invalid prefixes break the chain. max_scaled_change covers all statistics
  of that output. These diagnostics cannot establish convergence.

For an already audited Slurm study, the following read-only command checks
the audit marker and returns a single-method workbench envelope. Sampling
runs locally on the existing responses. Omit all sampling flags for a
ranking without intervals. Optional repeated --prefix-count values must
increase and end at the full base count.

    python slurm_study.py workbench --study study.json --evidence-dir evidence --replicates 400 --seed 0 --confidence 0.95

Retain the original audit marker. Sampling derives a new child view digest
while preserving the original delivery and numerical audit identities.

## EOPT-163 — inverse workbench for schema-1 tasks

Use the existing gui_view.py build and verify commands. For a completed
local task, save this request beside its job directory.

    {"schema":"eonopt.gui-view-request.v1","kind":"inverse-workbench",
     "evidence":{"root":"job"}}

For a relocated archive, include both the original problem and a map of
all experiment names to their archived spec files.

    {"schema":"eonopt.gui-view-request.v1","kind":"inverse-workbench",
     "evidence":{"root":"job","problem":"problem.json",
                 "specs":{"train":"train.json","holdout":"holdout.json"}}}

Each path runs the corresponding inverse evidence audit before projecting
diagnostics. The source contains the original view digest. Neither path
dispatches a model. Native periodic reports use a separate evidence format.

The eonopt.inverse-workbench.v1 payload includes the following fields.

- **identifiability** reports numerical rank and nullity of the weighted
  training Jacobian scaled by parameter range, excluding prior terms.
  QR pivots are in elimination order. Do not assign them to parameter
  names. A strong prior can give finite local SD even with deficient data
  rank. A large individual column norm does not imply independent effects.
- **parameters** includes the local SD divided by prior SD and an unclipped
  marginal Gaussian range centered at the fitted value with half-width
  1.95996398454 times the local SD. Check warnings and completion.stationary
  before interpreting it. It ignores truncation, nonlinearity and joint
  coverage. Schema-1 does not declare display units.
- **local_uncertainty** includes the covariance, correlation matrix and
  parameter order. **correlation_pairs** lists unique pairs in descending
  order of absolute correlation, retaining the sign.
- **residuals** summarizes the initial and final (prediction minus observation)
  divided by observation sigma. Means and RMS pool individual responses
  within each role. The largest magnitude entry keeps its sign. Use
  **experiments** for the underlying observed and predicted values.
- **history** starts with the first optimization callback and includes only
  reported accepted steps after that. Each point matches an ordered group
  of training receipts. Its objective is the training half sum of squared
  weighted residuals plus the Gaussian prior penalty. Holdout responses
  are excluded. Callback numbers indicate the first ordered match and
  include probes and cache hits in the count. The adapter does not replay
  acceptance decisions or independently certify iteration numbers.

## EOPT-164 — bounded profile likelihood

For an existing trusted schema-1 inverse problem, create a separate
profile request. This example assumes parameters x and y in that order
with both bounded by 0 and 2. The cutoff is an operator choice in
delta chi-square units. The controller does not assign a confidence level.

    {"schema":"eonopt.profile-request.v1",
     "axes":{"x":[0.0,0.5,1.0,1.5,2.0]},
     "starts":[[0.5,0.5],[1.5,1.5]],"cutoff":3.84,
     "max_model_callbacks":10000}

    python profile_likelihood.py preview --problem problem.json --request profile-request.json
    python profile_likelihood.py run --problem problem.json --request profile-request.json --root profile-run --expected-plan-sha256 DIGEST
    python profile_likelihood.py verify --root profile-run

Before running, review the preview's task identity, grid, starts, cutoff
and callback_upper_bound. Replace DIGEST with the returned plan_sha256.
Only run can execute models. It requires a fresh directory and performs
one bounded campaign. A failed campaign retains its evidence. It has no
automatic retry. Each new directory has a separate budget. Keep the
original runtime and problem files for replay.

The baseline minimizes the sum of squared standardized training residuals
over all parameters. There is no prior penalty or holdout contribution.
This assumes independent Gaussian errors with fixed supplied sigma.
For each grid coordinate, the algorithm fixes the named parameter and
refits all others using the problem's finite-difference solver controls.
Add a second named array under axes for a joint grid. Arrays are strictly
increasing physical values, with 2 to 256 values each. Output coordinates
follow axis_order in problem order. Each of 1 to 16 starts specifies all
parameters. Identical free-coordinate starts collapse after projection.
An entirely fixed point costs one training evaluation. The preview counts
all training experiments and reserves the full per-fit evaluation budget
even when deterministic evaluations can be reused. At most 4096 conditional
fits and one million model callbacks may be requested per campaign.

For the read-only GUI, use the usual build and verify commands with:

    {"schema":"eonopt.gui-view-request.v1","kind":"profile-likelihood",
     "evidence":{"root":"profile-run"}}

Replay repeats the optimization using saved raw responses checked against
request identities and receipt digests. This checks reproducibility with
the same optimizer. It cannot prove global optimality. Inspect all trials,
their reasons and the baseline before interpreting delta_chi2. A failed
best baseline or a materially better conditional fit suppresses all inside
decisions. A failed best conditional fit leaves that point null. For one
axis, sampled_components lists consecutive accepted grid samples, splitting
at unresolved or excluded points. A grid edge is not a measured crossing.
No interpolation, automatic coverage guarantee or posterior probability
is implied. For joint grids, plot the sampled mask and retain null cells.

### EOPT-164B — advance a profile in bounded batches

For a long grid, use the same profile preview and approval digest with a
new batch directory. Prepare validates the plan without running models.

    python profile_batches.py prepare --problem problem.json --request profile-request.json --root batch --expected-plan-sha256 DIGEST
    python profile_batches.py status --root batch
    python profile_batches.py advance --root batch --units 2 --expected-status-sha256 STATUS_DIGEST

One unit fits the full baseline or one conditional grid point across all
distinct starts. The first unit is always the baseline. Status shows the
next unit and its worst-case model callback count. Advance runs up to the
requested number of remaining units. Use the latest status_sha256 on each
advance. Completed callbacks count the logical evaluations in committed
fits, including cache hits. Partial units do not enter this count.

Each completed unit has an atomic checkpoint. After interruption, inspect
any remaining task or worker locks before manual recovery. Refresh status
and advance again. The controller skips completed units and can reconstruct
a partial fit from successful cached model runs. An attempt without a
success receipt blocks automatic redispatch. Keep the original runtime and
all evidence intact. Do not run multiple writers against one directory.

At ready_to_verify, advance performs only receipt replay. The controller
checks every saved fit against a full deterministic replay before publishing
profile.json. A complete batch supports the same profile_likelihood.py verify
and profile-likelihood GUI request as a single run. Status is a progress
summary. Use verify for the full numerical and raw response check.

## EOPT-165 — profile boundary refinement and joint regions

For a completed profile or batch, use this read-only GUI request with
gui_view.py build and verify. It replays receipts without launching models.

    {"schema":"eonopt.gui-view-request.v1","kind":"profile-regions",
     "evidence":{"root":"profile-run"}}

A valid baseline is required. For one axis, region.brackets lists adjacent
resolved grid samples on opposite sides of the cutoff. lower_inside tells
which endpoint passed. An unrefined bracket has status round_limit or
precision_limit. Each connected run of accepted samples is separate.
Unresolved points break runs. No crossing is inferred between two samples
with the same classification. Use an adequate initial grid to find narrow
or disconnected features.

To refine one-dimensional crossings, review a separate plan and its
additional callback bound. The tolerance is an absolute width in physical
parameter coordinates. The worst-case budget reserves one conditional
multistart fit per original crossing wider than tolerance per round.
No baseline fit is dispatched. The parent grid and original receipts
remain in their original directory.

    python profile_regions.py preview --parent profile-run --tolerance 0.001 --rounds 12 --max-model-callbacks 5000
    python profile_regions.py run --parent profile-run --tolerance 0.001 --rounds 12 --max-model-callbacks 5000 --expected-plan-sha256 DIGEST --root refined

Use a new sibling directory for refined. In the GUI request above, set
root to refined to verify and inspect the result. Keep both directories
and the original runtime available. Each midpoint fixes the profiled
coordinate and refits the remaining parameters. Refinement ends at the
requested width, the round limit, a floating-point limit or an unresolved
fit. A better conditional fit invalidates the reference and aborts the run.
No automatic retry or change to the original cutoff occurs.

For two axes, region.axes follows axis_order and inside[i][j] corresponds
to the physical point (axes[0][i], axes[1][j]). Components contain grid
indices connected by horizontal or vertical steps. Segments are pairs of
physical coordinates obtained by interpolating delta chi-square along cell
edges. A segment approximates the sampled contour. Cells with missing fits
or four edge crossings are reported by their lower-left indices in
incomplete_cells or ambiguous_cells. Leave these gaps open when rendering.
A component touching the grid edge may extend beyond the sampled region.
These diagnostics do not assign a confidence level to the supplied cutoff.

## EOPT-166 — Slurm arrays for multi-start profiles

Use the same profile_likelihood.py preview and approved plan digest described
above. Choose a new directory on a shared filesystem with atomic mkdir and
rename. Prepare and script do not submit jobs. Run the commands below on
the login host with a stable absolute installation and working directory.

    python profile_array.py prepare --problem problem.json --request profile-request.json --root array-run --expected-plan-sha256 DIGEST
    python profile_array.py status --root array-run
    python profile_array.py script --root array-run --expected-status-sha256 STATUS_DIGEST --workers 2 > profile.sh
    sbatch profile.sh

Use the latest status_sha256 in place of STATUS_DIGEST. Review the generated
script before submission. The worker count limits simultaneous array tasks
and must be between one and the number pending. Supply site-specific time,
memory, account and partition flags to sbatch as needed. Check the site's
maximum array index and size. Each task runs one single-process training
fit with CPUs set to the largest declared training thread count. Launcher
specifications are rejected. Python, model inputs and executables must
resolve at the same absolute paths on every node. Preserve the declared
environment and original working directory when using relative model paths.

The first slots fit the baseline, one per requested start. Each grid point
then receives one slot per distinct projected start, in the same order as
the sequential controller. A per-slot lock protects publication. Separate
per-request locks allow different slots to share deterministic evaluations.
Successful receipts are reused. Never steal a lock or remove an attempt
to force redispatch. A missing success receipt after an attempt requires
operator inspection.

Status reports filesystem checkpoints, not scheduler state. Pending slots
can include queued jobs. Reconcile the original job IDs with Slurm before
generating a replacement script. Once workers have stopped, refresh status
and regenerate the script for only the pending indices. A completed slot
returns its checkpoint on repeat invocation. The callback budget counts
logical training callbacks in the fits, not scheduler attempts or node hours.

After all slots complete, refresh status and finalize on the login host.

    python profile_array.py finalize --root array-run --expected-status-sha256 STATUS_DIGEST
    python profile_likelihood.py verify --root array-run

Finalize performs the sequential optimizer replay using only saved raw
receipts. Every trial and callback count must agree before profile.json
is published. The standard profile-likelihood and profile-regions GUI
requests both accept the resulting array-run directory.

## EOPT-167 — adaptive joint profile contours

Use an existing two-axis profile with a valid baseline. Supply separate
positive widths for the first and second physical axes in axis_order,
which follows the original parameter order. Preview replays the parent
from receipts and reports the first round size, the worst-case callbacks
per new point, and the point limit. Review these before running.

    python profile_regions.py preview --parent profile-run --tolerance 0.05 --y-tolerance 0.01 --rounds 4 --max-model-callbacks 5000
    python profile_regions.py run --parent profile-run --tolerance 0.05 --y-tolerance 0.01 --rounds 4 --max-model-callbacks 5000 --expected-plan-sha256 DIGEST --root joint-refined

Each round finds resolved cells whose corners lie on both sides of the
cutoff. It bisects each selected axis interval wider than the requested
width, extending the new grid lines across the rectangle so neighboring
cells share edges. Each new intersection is fitted once using all distinct
projected starts. Existing points are retained. Global grid lines may also
add points away from the boundary. This procedure can miss features inside
cells with uniform corner classifications.

The first round must fit the callback cap and the 4096 conditional-fit
limit. Later rounds stop before exceeding either limit, reserving the full
per-point cost even when evaluations hit the cache. Inspect region.rounds,
stop_reason, remaining_mixed_cells and next_round_points. A width target
only applies to resolved crossing cells. Inspect incomplete_cells and
ambiguous_cells separately. No error bound on the true contour is inferred.

Use the profile-regions GUI request with root set to joint-refined to replay
the refinement without dispatch. Keep the parent and its original runtime.
Both coarse and refined joint views expose region.paths. Vertices use
physical coordinates. Closed paths repeat the first vertex. Chains stop
at gaps or branch_vertices, and nearby distinct endpoints remain separate.
Do not join open paths to draw a filled confidence region. Existing
one-dimensional EOPT-165 results remain readable under their original
source digests. New execution requires a current preview.

## EOPT-168 — profile cutoff sweeps

Use one audited profile to compare several positive Δχ² thresholds. Save
the following as `sweep.json` next to a completed `profile-run` directory.
The root may also be a finalized batch or array, or a one- or two-axis
refinement. Keep the original profile, model inputs and runtime available.

    {"schema":"eonopt.gui-view-request.v1","kind":"profile-sweep",
     "evidence":{"root":"profile-run","cutoffs":[0.5,1,2,4]}}

Run the installed commands below from the tools directory, adjusting
request and output paths as needed. Evidence paths are relative to the
request file. Choose new output files outside all evidence directories.

    python gui_view.py build --request sweep.json --view sweep-view.json
    python gui_view.py verify --request sweep.json --view sweep-view.json
    python profile_report.py --request sweep.json --view sweep-view.json --html sweep.html

Each command replays the profile and any refinement once using saved
receipts. No model or scheduler is invoked. The HTML exporter independently
verifies the entire view against the request before publishing. The report
uses inline SVG and local CSS controls. Open it in a browser and switch
thresholds with the mouse or arrow keys. It selects the original cutoff if
present, otherwise the first level. The displayed digest identifies the
verified JSON envelope. To check a report, regenerate it from trusted
evidence and compare the files.

The `eonopt.profile-sweep.v1` payload accepts 1–16 strictly increasing,
finite positive cutoffs. It records the original cutoff, profile view
digest and, when applicable, refinement view digest. All levels share
`baseline_chi2`, physical `axes` in `axis_order`, and a flat `delta_chi2`
array. For two axes, use offset `i * len(axes[1]) + j`. A null value marks
an unresolved sample at every level. A resolved sample is inside when
its delta is less than or equal to the level's cutoff.

* `levels` reports `inside_count` and the number of samples `newly_inside`
  since the preceding threshold. The first level starts from an empty set.
  Each component lists the zero-based indices of its `previous` components
  at the preceding level. An empty list marks a newly observed component.
  Two or more indices indicate a merger on this grid.
* One-dimensional components give accepted sample ranges. Each entry in
  `crossings` gives a resolved bracket, the side inside and a linear
  estimate. Two brackets can meet at one exact threshold sample.
* Two-dimensional components use four-neighbor grid connectivity.
  `paths`, `branch_vertices`, `ambiguous_cells` and `incomplete_cells`
  follow EOPT-167. The report never closes gaps or fills open contours.

All cutoffs reuse the same grid, including any points added for the
original cutoff. A refinement width achieved there does not carry over
to other levels. Grid boundaries may truncate a region. These comparisons
do not establish statistical coverage or rule out unsampled components.

The checkout example `examples/profile_sweep_demo.py` runs a synthetic
model to create the initial evidence. Its joint Δχ² surface is
`(x² − 1)² + (y − x/4)²`. Compare 0.9 and 1.1 to see two sampled components
merge, then select 1.75 to see the contour reach the grid boundary.

## EOPT-169 — sensitivity-adapted profile design

Start from a completed, stationary local inverse task. Keep its original
problem, runtime, audit and evaluation receipts available. Save a request
such as the following in `design.json` next to the task directory.

    {"schema":"eonopt.gui-view-request.v1","kind":"profile-design",
     "evidence":{"root":"job","cutoff":4,"axis_points":7,"max_model_callbacks":10000}}

Omit `axes` for automatic selection or add e.g. `"axes":["resistance"]`
to the evidence to force a single named parameter. One or two distinct
names are allowed. The profile always uses problem order. Choose a
positive Δχ² cutoff and an explicit new callback cap (1 to 1,000,000).
Each axis has at most `axis_points` coordinates (3–64, default 5).

    python gui_view.py build --request design.json --view design-view.json
    python profile_design.py --request design.json --view design-view.json --output profile-request.json
    python profile_likelihood.py preview --problem problem.json --request profile-request.json

The exporter replays the inverse audit, checks the saved GUI view and
writes a new request without overwriting an existing file. These steps
do not execute a model. Check that the preview's `plan_sha256` matches the
digest printed by the exporter. Review the grid, starting point and callback
bound before running a separate profile as in EOPT-164. The design does
not authorize execution or extend a previous inverse-task budget.

### Reading the diagnostic

In the `eonopt.profile-design.v1` payload, `diagnosis` uses the weighted
training Jacobian at the regularized inverse estimate. Holdouts and prior
rows are excluded. Each column is multiplied by the physical parameter
range. A pivoted, reorthogonalized QR basis retains the numerical data
space at the inverse audit's relative threshold. Its rank must agree
with the audit. All subsequent projections use the same absolute threshold.

* `scaled_norm` measures the size of the individual column.
  `conditional_norm` measures its residual after projecting out the other
  columns. `weak_column` marks a column at or below the threshold.
  `compensated` marks a stronger column whose residual falls to that
  threshold. `independent` means the residual exceeds the threshold.
  These labels describe local linear information only. Check active bounds
  and warnings before interpreting unconstrained projections.
* Automatic selection starts with the smallest conditional norm. Values
  below or at threshold tie, with larger individual norms preferred.
  The second axis maximizes the first column's residual when that partner
  is also held fixed. Ties within threshold favor the same priority order,
  then problem order. A single available parameter gives a 1D design.
* `axis_norms` and signed `axis_cosine` use projections that remove only
  the unselected parameters. A null cosine means only one axis was
  selected or a direction is numerically weak. For example, if observations
  depend on x + y only, the individual parameters can compensate for each
  other. With both fixed, the projected columns are parallel.

### Grid construction and limits

The design retains the bounds and recovered coordinate of each selected
axis, adding a midpoint when the fit is at a bound. It proposes interior
points on either side at distance `range × sqrt(cutoff) / axis_norm`
when the signal is resolved. It then bisects the widest remaining gaps.
Grid lines are added in order of increasing axis size, breaking ties in
problem order. The callback reservation includes one baseline fit and
all grid intersections with one start. Each fit reserves the optimizer
budget per training experiment, except that a fully fixed point costs
one callback per training experiment. If the anchors cannot fit, the
request fails and reports the minimum cap.

This is an initial grid adapted to local derivatives. The subsequent
profile fits use a data-only objective and can shift the baseline.
Strong nonlinearity, other minima and active bounds can invalidate the
predicted scale. Inspect actual fits and use EOPT-165 or EOPT-167 for
further refinement of observed crossings.

## EOPT-170 — shared profile refinement

Use `--cutoffs` to refine several observed boundaries on the same grid.
Start with a completed profile, including a finalized batch or array.
Keep the parent directory and its original runtime. For this example,
use the `run` folder from the joint adaptive example in the README.

    python profile_regions.py preview --parent designed-demo/run --cutoffs 0.16 0.5 0.9 1.1 --tolerance 0.2 --y-tolerance 0.2 --rounds 3 --max-model-callbacks 65
    python profile_regions.py run --parent designed-demo/run --cutoffs 0.16 0.5 0.9 1.1 --tolerance 0.2 --y-tolerance 0.2 --rounds 3 --max-model-callbacks 65 --expected-plan-sha256 DIGEST --root refined

Choose 1–16 positive, strictly increasing Δχ² cutoffs. Supply widths in
physical axis order and omit `--y-tolerance` for one dimension. The original
cutoff is targeted only if included. Omitting `--cutoffs` retains the
single-cutoff EOPT-165/167 algorithms, including the full-round budget
requirement for joint grids. Existing results remain replayable. Obtain
a fresh preview before any new execution.

**Review the plan.** Preview verifies the parent without running the model.
Inspect `first_round.splits` in axis order and `first_round.shape` for the
proposed grid. Compare `new_points` with `full_round_points` to see how much
of the first round fits. `minimum_new_points` is the cost of the cheapest
eligible split in points. Review `callbacks_per_point` and
`callback_upper_bound`, then substitute the returned `plan_sha256` for DIGEST.
Only run can dispatch models. Use a new sibling directory. A change to
the thresholds, widths, cap, round count, parent or implementation
requires a new preview.

**How points are chosen.** Each fully resolved interval or rectangular
cell contributes one hit per cutoff in the half-open range from the minimum
corner delta (inclusive) to the maximum (exclusive). Cells with missing
fits contribute no hits. For each axis interval wider than its tolerance,
sum the hits across its cells. The score is the hit count times the
width-to-tolerance ratio divided by the number of new points needed.
The highest scoring affordable midpoint is selected first. Ties use axis
order and then the lower coordinate. The cost is one point in 1D or the
current size of the other axis in 2D. Each added line changes the cost of
perpendicular lines. All selected lines extend across the grid so the
next round can share intersections and edges.

New intersections are fitted once with the original projected starts.
Each reserves the worst-case training callbacks even on cache hits.
The baseline and original points are retained. A better conditional
fit invalidates the baseline and aborts the run. After every batch the
controller uses the new deltas to recompute priorities. The round limit,
callback cap and 4096 additional conditional-fit limit all apply.

**Inspect the result.** The `profile-regions` view keeps the geometry for
the original cutoff. `region.rounds` records the pre-split diagnostics and
chosen lines for each round. `region.targets` reports the final crossing
cell count, number still too wide and largest observed widths per target.
Check `unresolved_cells` separately. A stop at `point_limit` means no
remaining line fits. `round_limit` and `precision_limit` can also leave
wide cells. `width_reached` applies to resolved, sampled crossings only.
`no_resolved_crossing` does not rule out a boundary inside an unsampled
or incomplete cell.

For interactive comparisons, follow EOPT-168 with the following request.
Build a new view and export its HTML report. Extra display cutoffs are
allowed and marked as untargeted. Both operations replay saved evidence
without dispatching the model.

    {"schema":"eonopt.gui-view-request.v1","kind":"profile-sweep",
     "evidence":{"root":"refined","cutoffs":[0.16,0.5,0.9,1.1,1.75,3]}}

## EOPT-171 — checkpointed refinement arrays

The refinement array controller runs an approved EOPT-170 plan in
restartable rounds. Each slot owns one new physical grid point and all
its distinct projected starts. A round must finish and pass replay
before any slots in the next round become available.

### Prepare a checkpoint directory

Save the full preview JSON, inspect the proposed splits and budget,
then supply its `plan_sha256` as DIGEST. Use a fresh sibling directory
and a completed profile parent. The regular single-cutoff controller
remains available. To use checkpointing for a single threshold, pass
one number to `--cutoffs`.

    python profile_regions.py preview --parent designed-demo/run --cutoffs 0.16 0.5 0.9 1.1 --tolerance 0.2 --y-tolerance 0.2 --rounds 3 --max-model-callbacks 65 > refinement-plan.json
    python profile_refinement_array.py prepare --plan refinement-plan.json --expected-plan-sha256 DIGEST --root refinement-job
    python profile_refinement_array.py status --root refinement-job

These commands do not dispatch a model. Keep the controller, interpreter,
parent files, model inputs and runtime environment available. Use a shared
filesystem with atomic directory creation and rename. Run all steps from
the same working directory if inputs include relative paths. Training
models must be deterministic and single-process. Launcher specifications
are rejected. Threaded models are supported.

### Complete the pending slots

Read `status_sha256` from the latest status for each command that takes
STATUS. Use the local command to execute at most the requested number of
pending slots in the current round. It stops at the round boundary.

    python profile_refinement_array.py local --root refinement-job --expected-status-sha256 STATUS --points 2
    python profile_refinement_array.py status --root refinement-job

For Slurm, generate the script on the login host where paths match those
on the compute nodes. Set the concurrency limit between one and the
number of pending slots. Review the script, array limits and site resource
options before submitting it yourself.

    python profile_refinement_array.py script --root refinement-job --expected-status-sha256 STATUS --workers 3 > round.sh
    sbatch round.sh

The script requests one task, the largest declared training thread count
and only the pending array indices. The worker reads `SLURM_ARRAY_TASK_ID`
and checks the round digest embedded in the script. Slot numbers start
at zero again each round. An old script cannot dispatch the same slot
number against a new grid.

### Verify and advance

Refresh status when the workers have stopped. If both `pending` and
`locked` are empty, use the latest digest to advance.

    python profile_refinement_array.py status --root refinement-job
    python profile_refinement_array.py advance --root refinement-job --expected-status-sha256 STATUS

Advance rechecks the parent and replays the round from raw receipts
without calling a solver. The result is either a new array with new
coordinates and a new digest, or `published: true`. Repeat the local
or Slurm steps for each new array. Publication performs a full serial
replay, compares the saved fits and total callback count, and writes
`regions.json`. Use `refinement-job` as the root in a profile-regions
or profile-sweep request. The output uses the original refinement schema.

### Recovery and accounting

* `array.round` is one-based. `array.coordinates` follows slot order.
  `array.offset` counts points from earlier rounds. `completed` and
  `completed_callbacks` count saved points and logical callbacks across
  rounds. The plan's bound covers the whole refinement. Scheduler retries
  and node hours are outside this count.
* Status reads filesystem checkpoints. It cannot tell whether a pending
  slot is queued in Slurm. Reconcile job IDs before rescheduling or
  switching execution modes. A repeated completed slot reuses its
  checkpoint. An interrupted fit can reuse verified evaluation receipts.
* A live lock blocks conflicting work. Inspect stranded locks and failed
  attempts with the cluster operator. The controller never steals a lock
  or automatically repeats an attempt without a success receipt. Keep
  earlier round checkpoints and parent evidence for the final replay.

## EOPT-172 — observed boundary stability

Use `--stable-shift` with `--cutoffs` to allow early stopping when interpolated
boundaries move little across successive refinements. The switch is optional.
Omitting it keeps the original width, precision, round and point limits.
Keep those limits in place even when monitoring movement.

### Run a comparison

Use the one-dimensional double-well example from the README. Review the
preview, then supply its `plan_sha256` in place of DIGEST. Use a new sibling
directory. The same JSON preview can instead be passed to the EOPT-171
array controller. The threshold and comparison code are bound to the plan.

    python profile_regions.py preview --parent curve-demo/run --cutoffs 0.16 0.5 0.9 1.1 --tolerance 0.01 --rounds 5 --max-model-callbacks 56 --stable-shift 0.001
    python profile_regions.py run --parent curve-demo/run --cutoffs 0.16 0.5 0.9 1.1 --tolerance 0.01 --rounds 5 --max-model-callbacks 56 --stable-shift 0.001 --expected-plan-sha256 DIGEST --root stable-curve

For a joint grid, also specify `--y-tolerance`. The width tolerances use
physical parameter units. The shift limit is a single dimensionless value
in (0, 1]. Each axis is scaled to [0, 1] over its sampled extent. For
example, 0.001 corresponds to 0.004 in a single parameter spanning −2 to 2.

### How the comparison works

* In one dimension, each old interval must retain its crossing count.
  The check measures the displacement of the linearly interpolated crossing.
* In two dimensions, each old cell must keep the same pair of crossed
  edges or stay empty. The refined segments must form one chain between
  the corresponding edges. The check takes the largest endpoint displacement
  and the largest distance of an interior vertex to the previous segment.
  Distances are Euclidean in normalized coordinates.
* A round qualifies only when the maximum shift at **every** requested
  cutoff is within the limit. Two consecutive qualifying rounds are
  required. Each must include every proposed split. A partial round,
  missing fit, threshold exactly on a sample, ambiguous or degenerate
  segment, changed crossings, or a target with no observed crossing
  resets the streak. After a restart the array controller reconstructs
  comparisons from the saved points before scheduling more work.

### Interpret the stop

`region.rounds[i].stability.levels` records the status and maximum movement
by cutoff. A null shift indicates a blocked comparison. The final
`region.stability` includes the consecutive count and `skipped_next_points`,
the number of points the next affordable round would have fitted.
The latter excludes hypothetical later rounds. `stable_geometry` is
reported only if another round could otherwise run. Brackets can still
exceed the requested physical widths. The profile-sweep view and HTML
report show the comparison for targeted cutoffs.

On the synthetic curve above the width-only run added 54 points over
four rounds. With a 0.001 shift limit it added 26 over two rounds.
Across the four cutoffs the largest absolute crossing error against
the analytic roots of `(x² − 1)² = cutoff` rose from about 0.000028
to 0.000456. The check measures recent movement of the sampled geometry.
It cannot bound true error, certify statistical coverage or detect all
unsampled components.

Completed EOPT-170/171 region files remain replayable with their recorded
source digests. Finish an in-progress array with its original installation.
New runs require a current preview.

## EOPT-173 — continue a completed refinement

Use this workflow after a stability stop, a round or point limit, or a
change in the desired widths or cutoffs. For an unfinished checkpointed
round, use the existing EOPT-171 directory and its status command.

### From exploration to narrow brackets

Start with the completed `stable-curve` example in EOPT-172. Supply the
refinement directory itself to `--parent`. Choose a new sibling directory
for the output. Review the **new** preview and substitute its
`plan_sha256` for DIGEST.

    python profile_regions.py preview --parent stable-curve --tolerance 0.01 --rounds 5 --max-model-callbacks 28
    python profile_regions.py run --parent stable-curve --tolerance 0.01 --rounds 5 --max-model-callbacks 28 --expected-plan-sha256 DIGEST --root narrow-curve

Omit `--cutoffs` to reuse the last stage's targets. For an older
single-cutoff refinement, this defaults to the original profile cutoff.
Supply a new list to target other boundaries on the same physical axes.
Include `--y-tolerance` for a joint grid. Each stage starts a new stability
history. Early stopping is disabled unless you supply `--stable-shift`
again. The baseline, original starts, optimizer settings and sampling
extent stay fixed. Unresolved samples remain unresolved.

To switch from a completed serial stage to an array, save the new
preview JSON and use EOPT-171 prepare with a fresh root and the new plan
digest. The reverse direction works as well. After a stage finishes,
use its directory as the next parent. Keep the original installation
for any arrays still in progress.

### Evidence and cost

The saved plan's `parent` points to the original profile. Its ordered
`history` records the preceding refinement roots, verified view digests,
points added and logical callbacks. Keep the entire chain available at
its original paths. The controller checks each stage against the raw
receipts before building the new grid. New results and cache entries
go to the new directory. A missing, changed or repeated stage blocks
replay. No baseline or inherited conditional fit is dispatched again.

* `inherited_points` counts the original grid and every earlier addition.
  `prior_refinement_callbacks` excludes the original profile calculation.
* The callback cap, conditional-fit limit and round count apply to new
  work only. `first_round` describes additions to the combined grid.
  Review its size and `callback_upper_bound` before execution.
* Use `profile-sweep` with the latest root to see all samples. The
  report shows the stage number, inherited points, this stage's callback
  count and cumulative refinement callbacks. For a joint grid, each
  `regions.json` stores only that stage's new fits in `added_points`.

In the example, the initial 41-point curve gained 26 points before the
stability stop. The width pass inherited 67 points and added 28 more.
The resulting 95 samples matched a single width-only refinement using
54 additional callbacks. With different thresholds or partial rounds,
the selected grid can differ from a fresh campaign.
