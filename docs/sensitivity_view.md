# EOPT-155C — audited sensitivity GUI data contract

The installed Python tool sensitivity_view.py builds or verifies a
read-only eonopt.sensitivity-view.v1 JSON view of a completed Sobol/Jansen
or Morris campaign. It reads trusted original parameter space, manifest,
collection plan, response shards and native delivery. It does not invoke
the native CLI, a physical model, a scheduler, or an external GUI.

    python sensitivity_view.py build --space space.txt --manifest manifest.json --plan plan.json --receipt delivery.json --shards-dir shards --view view.json
    python sensitivity_view.py verify --space space.txt --manifest manifest.json --plan plan.json --receipt delivery.json --shards-dir shards --view view.json

For an existing sampling report, add --sampling sampling.json to both
commands. The tool recomputes the independent sensitivity audit from the
raw response rows. When a sampling report is supplied, it reruns the
bounded deterministic statistical calculation using the supplied replicate,
seed, confidence and prefix controls, then compares the complete canonical
report. It does not trust an audit flag, interval array or rehashed
summary alone. A missing optional sampling report means no requested
intervals, not zero-width confidence intervals.

## Data contract

- source: SHA-256 binding of space, native CLI identity declared by the
  original manifest, design, collection, evaluation, responses, delivery,
  independent audit and optional recomputed sampling report.
- design: method, base count, row count, seed and Morris levels.
- parameters: ordered names, physical bounds, linear/log scale.
  The original space format contains no parameter units; none are invented.
- outputs: ordered response names/units and independent scaled audit
  difference; sampling status, valid and invalid replicate counts,
  whole-design prefix diagnostics, and named statistic series.
- series: explicit statistic and units; ordered values bind each parameter
  name to the native estimate, independent reference, optional full-sample
  bootstrap estimator and percentile interval. Sobol first/total indices
  are dimensionless. The variance is one scalar with squared response
  units and a null parameter. Morris signed mean, absolute mean and
  sample deviation are in response units per normalized coordinate.
- sampling: null if not supplied; otherwise the verified bootstrap
  controls, resampling unit, prefix order and work budget.

Keep finite-sample Sobol estimates outside [0,1]; no clipping, absolute
value conversion, forced sum or ranking is performed. Preserve invalid
prefix reasons and unavailable intervals as null. The interval status
distinguishes not_requested, exploratory_small_sample,
unavailable_degenerate_resamples and estimated. These are pointwise
empirical sampling intervals, not physical-model uncertainty, an automatic
convergence certificate, simultaneous coverage or clinical uncertainty.
The prefix estimate arrays retain manifest parameter order.

Input files, total shard bytes, sample work and output size inherit
existing workbench limits. The view is independent of shard partition,
order and identical retry rows. The CLI rejects an output alias or an
output inside the shard collection directory. Build atomically publishes
canonical JSON only after checks; verify recomputes and compares the
entire view and its digest. Exact replay of a sampling report assumes a
consistent numerical runtime; a different runtime may require a freshly
computed report from trusted inputs. Unsigned hashes do not authenticate
the physical model or establish execution provenance. The interface is
a presentation adapter, not actual EONCardio GUI integration or a
multifidelity comparison interface.

## Validation

Actual local Python 3.13.5: six regression methods passed; one native CLI
integration method was skipped because the native executable was not
available in the local checkout. Tests exercise nonclipped Jansen values,
physical/normalized units and log parameters, rehashed forged delivery and
sampling report rejection, missing rows, degenerate resample intervals,
partition invariance and relocation/atomic CLI verification. The fixture
native design/replay subprocess is mocked in these tests; the independent
reference and bootstrap, collection, audit and view are the actual
Python implementations. All seven copied workbench dependency blobs match
the repository exactly. Tested new source/test blobs:
81d7cd2bea46d576b5966719be01a65204571f61 /
855a025f3408ad6d9adda12b8e4d290f44ab6a24.
Root CTest supplies the actual built native CLI for the remaining mixed
linear/log Sobol and Morris integration test. Installation includes the
tool and this contract; relocated workbench smoke help registered.
Full current-head cross-platform CI is required before merging.
No historical physical solves rerun.
