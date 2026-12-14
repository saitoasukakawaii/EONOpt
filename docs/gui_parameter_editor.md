# EOPT-156A — transactional parameter editor backend

The installed standard-library editor uses the existing gui_parameters
compiler and the versioned parameter contract. It enables a GUI to preview
and publish a new configuration revision without editing the original model,
configuration or result files. It is a local backend, not a graphical widget,
a solver execution service, or a filesystem sandbox.

    python gui_parameter_editor.py preview --config config.json --request edit.json
    python gui_parameter_editor.py apply --config config.json --request edit.json --result revision.json
    python gui_parameter_editor.py verify --config config.json --request edit.json --result revision.json

Supply the same ordered --model-spec arguments (if any) used to compile the
base configuration. First obtain base_contract_sha256 from the compiled
contract's contract_sha256 field. A request must have exactly these keys:

    {
      "schema": "eonopt.parameter-edit.v1",
      "base_contract_sha256": "<existing contract_sha256>",
      "edits": [
        {"kind":"parameter","name":"R","changes":{"unit":"Pa*s/m^3","initial":150000000}},
        {"kind":"response","name":"pressure","changes":{"unit":"Pa"}},
        {"kind":"observation","group":"train","name":"pressure","changes":{"unit":"kPa","sigma":0.3}}
      ]
    }

Parameter changes allow unit, lower, upper, initial, scale, and prior. Prior
is null to remove it, or {"mean":number,"sd":number} to add or replace both
fields. Changed numerical values use the new display unit if unit is also
changed. Unchanged numerical fields are converted from their old display
unit; the editor compares their recomputed solver-coordinate values with
relative tolerance 4e-15 and rejects excessive precision loss. This is not
bitwise equality or a guarantee of preserving an old evaluation cache key.
Observation edits allow unit, value and sigma. Response edits change only
the display unit. The declared solver units, quantities, model ordering,
observation roles and names cannot be changed through this editor. Such
structural changes require a new validated configuration.

The request contains one to 1024 distinct edit targets. The original
contract (including supplied model-spec digests) must exactly match the
expected base digest. The complete candidate is compiled before publication;
bad bounds, units, priors, observation scales, duplicate targets, missing
names or stale input reject the whole batch. A changed base requires a
fresh preview, not an automatic overwrite or rebase.

The result schema eonopt.parameter-edit-result.v1 contains base and request
digests, new config, its compiled contract, scope and edit_sha256. Preview
returns canonical JSON on stdout without creating a file. Apply publishes
the result atomically to a new path outside the input files, using the
compiler's no-clobber hard-link protocol. Verify recomputes the entire
result from original inputs and rejects even a rehashed altered result.
Input and output size limits inherit the compiler's 4 MiB JSON bound.
The embedded config can be used as the next trusted draft. Immutable
draft revisions are not an authenticated audit trail or database lock.

Local validation: six actual Python unittest methods passed using the
exact upstream compiler Git blob bdf3f81f0ab9efc8834dfccd86760747e42153c1.
New tested source/test blobs:
572d79ebc5b6d42c30a4be69b4f49fa09ef41219 /
9762d838b9057d7c73f475f210e9b0ad08b7fe7c.
Coverage includes unit-preserving edits, simultaneous unit/value edits,
prior and scale changes, stale model/configuration, invalid batches,
preview, no-clobber publication and recomputed verification.
Root CTest and installed help smoke are registered. Full clone was blocked
by GitHub DNS; complete integrated CI remains required. No physical
solver run or historical physical replay was performed.
