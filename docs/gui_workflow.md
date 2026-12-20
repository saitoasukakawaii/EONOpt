# EOPT-156E/F/G — audited multi-provider workflow and joint model configuration

The native joint-periodic provider currently covers the fixed, pinned
synthetic RC fixture only. The workflow accepts existing summary/row
evidence through gui_view.py's independent audit; it does not rerun the
native solver or accept arbitrary periodic models.

    python gui_workflow.py build --request request.json --workflow workflow.json
    python gui_workflow.py verify --request request.json --workflow workflow.json

Each entry in eonopt.gui-workflow-request.v1 has model_id, case_id, kind,
request (path to the corresponding existing gui_view request), and
expected_envelope_sha256 (from the separately approved audited view).
The model/case pair is unique. Before any provider audit, the workflow
checks every entry, validates each approval as 64 lowercase hexadecimal
digits and resolves child requests and output exclusions. A malformed
entry at the end therefore costs no earlier provider replays.
The workflow recomputes each independent
audit, compares the approved digest, preserves each complete provider
envelope and its qualifications/units, and publishes without clobbering.
An inverse covariance, sensitivity sampling interval and prospective
periodic covariance are not merged into a single statistical quantity.
The output is bounded to 64 MiB; at most 32 entries.

    python gui_model_map.py build --request mapping.json --map compiled.json
    python gui_model_map.py verify --request mapping.json --map compiled.json

eonopt.joint-model-map-request.v1 contains global_config (a parameter
configuration with parameters and responses but no observations) and
experiments (2–64). Each experiment has name, model_id, role (train or
holdout), spec, spec_sha256, parameters and responses. Parameter rows
have name (local), global (global parameter name), unit (local solver
unit). Response rows have name, global, unit, observation_unit, value
and sigma. Exact local model parameter/response order must match the
hashed spec. Different experiments may use reordered subsets of shared
global parameters, mixed linear/log coordinates and differing units.
The compiler converts bounds, initial points, optional priors and
observations; rejects duplicate or untrained global parameters, repeated
experiment identities, stale specs and incompatible units. It preserves
train/holdout roles and does not copy executable commands.

Both tools are trusted local declarative/read-only interfaces. Hashes
are integrity checks, not signatures. The mapping is NOT an executable
joint inverse problem: connecting arbitrary heterogeneous maps to the
native residual/adjoint interface still needs a general native driver.
No graphical frontend, physical calibration or clinical approval is
claimed. Unit tests and a mixed-provider integration gate are registered in CTest.
The latter uses the existing manufactured inverse execution, independent
sensitivity and pinned periodic fixture evidence. The relocated installed
workbench also tests the bound plan, budget, independent audit and workflow.
