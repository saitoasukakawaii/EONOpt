# EOPT-156B — GUI inverse task planning and assembly

The standard-library gui_inverse_plan.py bridges the compiled EOPT-155F
parameter configuration and the existing schema-1 inverse task controller.
It does not launch a model, submit a job or claim successful execution.

    python gui_inverse_plan.py preview --config config.json --request request.json
    python gui_inverse_plan.py build --config config.json --request request.json --problem problem.json
    python gui_inverse_plan.py verify --config config.json --request request.json --problem problem.json
    python gui_inverse_plan.py prepare --config config.json --request request.json --problem problem.json --root job --expected-plan-sha256 APPROVED_SHA256
    python inverse_task.py run --root job
    python inverse_task.py verify --root job

Only run the last three commands for trusted local executable specs and an
explicitly authorized solver job. The legacy external inverse supports at most
32 linear-coordinate parameters with both physical Gaussian prior fields.
It is not the general native log-coordinate joint periodic solver.

Compile the base contract using the same configuration and all bound model
specifications in observation group order. A request has this exact layout
(the digest placeholders must be replaced with actual lowercase SHA-256):

    {
      "schema":"eonopt.inverse-plan-request.v1",
      "base_contract_sha256":"<compiled contract_sha256>",
      "bindings":[
        {"name":"train","spec":"train.json","spec_sha256":"<exact file bytes SHA-256>"},
        {"name":"holdout","spec":"holdout.json","spec_sha256":"<exact file bytes SHA-256>"}
      ],
      "options":{"budget":40,"iterations":10,"fd_step":0.0001,"gradient_tolerance":0.000001},
      "max_model_callbacks":46
    }

Each observation group has exactly one explicit binding; the input binding
list may be unordered, but the output follows original observation order.
At least one training and one holdout group are mandatory. Each resolved
spec path and declared (configuration_id, data_id) pair must be distinct.
The model must be deterministic and declare ordered parameter/response
names matching the configuration. All original spec bytes are hashed before
strict JSON parsing; the compiled contract binds the canonical model
objects too. Names, roles, converted physical priors, observation values and
sigma are taken from the validated configuration, not overridden by bindings.
The generated problem has exactly the existing schema-1 fields and
absolute paths to existing local model specs (not copied executables).
Neither the plan nor problem embeds model commands or environment values.

The callback bound is (budget + 2 + 2*n_parameters)*n_training +
2*n_holdout, identical to the inverse task controller's declared
per-attempt accounting. A smaller explicit cap rejects the plan before
reading model specs. It counts cache hits and successful declared
callbacks, not independently instrumented failed process launches,
wall time or cumulative retries.

Preview returns a canonical eonopt.inverse-plan.v1 object with the generated
problem, exact problem-file byte hash (including final newline), contract,
request and plan digests, spec identities, bound and scope. Build atomically
publishes only the schema-1 problem JSON at a new filename, and emits the
same plan on stdout for a GUI or trusted caller to retain. Verify rebuilds
from the original configuration, request and specs and compares the exact
problem bytes. No output may alias any source file. No-clobber publication
requires hard-link support. The compiler's 4 MiB JSON limits apply.

## EOPT-156C: approved plan binding

Retain the plan_sha256 from the approved preview/build. An optional
`--max-total-model-callbacks N` at prepare separately authorizes a
conservative cumulative callback reservation cap (see inverse_task.md).
The GUI plan's per-attempt cap retains its original meaning. The prepare
command recomputes the plan, requires the supplied approval digest,
verifies exact problem bytes and invokes the controller with the expected
problem/spec hashes and callback bound. The controller checks those
against the same parsed snapshot it persists, before creating the new
task root. Its sealed task.json includes an optional plan_binding with
the plan, contract and request digests, spec and problem digests and
approved/declared callback limits. Legacy standalone prepare remains
supported. Run, independent verify and the audited GUI view recheck the bound snapshot;
the view carries the approved plan digest in its source metadata. No
model is dispatched during prepare. The underlying problem loader hashes
the exact bytes parsed for both problem and model specs.

This is identity binding, not a multi-file transaction or protection
against a hostile concurrent writer. Keep trusted inputs and runtime
material immutable. The planner does not validate executable presence,
environment or all runtime inputs; the controller does that at prepare
and rechecks before execution. The binding retains provenance digests,
not the full GUI configuration. Retain the approved plan externally.
Absolute spec paths mean the problem is not a portable bundle. Declared units,
distinct identity labels and unsigned hashes are not physical validation,
proof of statistical independence or authentication. No actual GUI
frontend or clinical use is claimed.

Local validation: seven actual Python regression methods passed against
the exact upstream compiler blob bdf3f81f0ab9efc8834dfccd86760747e42153c1.
Tested new source/test Git blobs:
9b3dfeed73b49d80dc9904d08f33ecc0ad26b97f /
9db835cc55e45754ed8b7ddbc5d3daf2dbb3c140.
Root CTest also registers a new manufactured linear model from percent
and kPa inputs through schema-1 prepare/run, independent receipt audit,
analytic MAP/covariance and held-out prediction, unified GUI view and
zero-dispatch verification. This integration and relocated install smoke
remain pending CI; the local full clone is blocked by GitHub DNS.
No historical physical simulations were rerun.
