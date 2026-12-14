# EOPT-155F — declarative parameter and response contract

This optional standard-library tool compiles a strict
eonopt.parameter-config.v1 JSON file to eonopt.parameter-contract.v1.
It performs no optimization, model dispatch, scheduler submission or
modification of existing models. It is intended for trusted local GUI
configuration and future task assembly.

    python gui_parameters.py units
    python gui_parameters.py compile --config config.json --contract contract.json
    python gui_parameters.py verify --config config.json --contract contract.json

Repeat --model-spec spec.json for each trusted existing external model
whose declared parameter and response name/order must match. Supply the
same ordered model specs on verify.

Example configuration:

    {
      "schema": "eonopt.parameter-config.v1",
      "parameters": [
        {"name":"R","quantity":"resistance","unit":"mmHg*s/mL",
         "solver_unit":"Pa*s/m^3","lower":0.5,"upper":2.0,"initial":1.0,
         "scale":"linear","prior_mean":1.2,"prior_sd":0.3}
      ],
      "responses": [
        {"name":"pressure","quantity":"pressure","unit":"mmHg",
         "solver_unit":"Pa"}
      ],
      "observations": [
        {"name":"train","role":"train","responses":[
          {"name":"pressure","unit":"kPa","value":12.0,"sigma":0.3}
        ]}
      ]
    }

Parameter lower/upper/initial and optional paired prior_mean/prior_sd are
in the declared display unit. Priors are Gaussian in physical coordinates,
not transformed coordinates. Parameter and response names are ordered and
unique within their own layouts. Every optional observation group has
a unique name, a train or holdout role and responses in the exact declared
order; both values and strictly positive standard deviations are converted
from each observation's declared unit into the solver unit. This preserves
the dimensionless weighted residual when model predictions are expressed
in the same solver unit. The caller is responsible for correct units,
independence, prior validity and physically meaningful bounds.

The cardio-v1 registry contains 14 explicit quantity classes (including
pressure, volume, flow, resistance, compliance, elastance and inertance).
It is a finite case-sensitive allowlist of multiplicative conversions,
not a general SI/UCUM parser. Its fixed numerical convention is
1 mmHg = 133.322 Pa. Unsupported or dimensionally incompatible unit
strings, invalid or nonfinite values, conversion overflow or underflow
to zero, nonpositive sigma, collapsed bounds, invalid logarithmic bounds,
duplicate names and inconsistent model/observation ordering fail closed.

The contract contains original metadata, converted solver_values,
display_to_solver factors, native space_text (ASCII and binary64
round-trip decimal precision), space_sha256 over its exact bytes and
collection_outputs in solver units, plus the converted observations.
Save space_text unchanged to use it with eonopt_cli. The
legacy_inverse_parameters fragment is non-null only for at most 32
linear-scale parameters with both physical prior fields. The old
schema-1 inverse workbench does not support logarithmic coordinates.
This fragment is not a complete inverse problem, and the observation
groups are not automatically bound to solver specs or approved as
independent experiments.

config_sha256 and optional ordered model_layout_sha256 entries hash the
canonical input JSON objects; the latter bind each complete supplied
model specification but validate only its name/order metadata. No claim
is made that a solver actually uses the declared units or that its
physical model is correct. The entire output is bound by
contract_sha256. Verify recompiles from the original configuration and
optional specs and compares the entire canonical contract; a rehashed
tampered result is rejected. Paths and command strings from model specs
are not copied into the result. Hashes are not authentication.

Input JSON and output are bounded to 4 MiB per file; the parameter and
response counts are at most 256, observation groups and model specs at
most 64. Build publishes atomically to a new filename on a filesystem
supporting hard links, refuses to overwrite inputs or existing files,
and never executes model commands.

Validation: seven actual standalone Python tests passed locally, with
exact source/test Git blobs bdf3f81f0ab9efc8834dfccd86760747e42153c1 /
119555082d9ee8fa147f774781d8f86625a9f961. Root CTest additionally checks
actual native mixed linear/log LHS stratification and Sobol layout
using the compiled space. The native test and installation smoke are
registered but not locally executed because GitHub clone DNS failed.
Current-head CI and prerequisite merges are required before acceptance.
No historical physical cases were rerun.
