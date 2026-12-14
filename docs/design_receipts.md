# Identity-bound sensitivity replay (EOPT-120–122)

The standard-library Python wrapper `tools/design_receipts.py` uses the existing native
Sobol/Morris multi-response CLI, not a second sensitivity implementation. It is
installed with the other Python workbench tools.

Prepare a design:

```sh
python tools/design_receipts.py prepare --cli ./build/eonopt_cli --space space.txt --method morris --count 20 --seed 42 --levels 4 --output design.json
```

For Sobol, use `--method sobol` and omit `--levels`. The resulting
`eonopt.design.v1` document contains the ordered physical points, parameter
names, design settings, exact parameter-space and CLI binary SHA256, design
SHA256 and a distinct row ID for each row (including repeated points).
Dispatch each point together with its row ID. Collect the external solver
responses in this JSON shape:

```json
{
  "schema": "eonopt.responses.v1",
  "design_sha256": "<from design.json>",
  "outputs": [{"name": "pressure", "unit": "Pa"}, {"name": "flow", "unit": "m3/s"}],
  "rows": [{"id": "<row id from design.json>", "values": [12000.0, 0.0002]}]
}
```

The example shows just one row; supply every row exactly once, in any arrival
order. The output metadata order defines the value-column order; use unit "1"
for dimensionless quantities. To replay:

```sh
python tools/design_receipts.py replay --cli ./build/eonopt_cli --space space.txt --manifest design.json --responses responses.json --output sensitivity.json
```

Replay regenerates the native design using the identical executable and space
bytes, compares the full canonical manifest, rejects missing, duplicate,
foreign and nonfinite responses, restores native row order and performs the
existing multi-response reductions. The result binds design and canonical
response hashes, parameter order and named/unit-labeled index vectors. No
external physical solver is invoked by this wrapper. JSON is published by atomic
replacement only after complete validation and successful reduction; existing
output is unchanged on rejection. Explicit limits: 64 MiB JSON/input, 100,000
design rows, 256 parameters/outputs and one million design or response cells.

**Scope:** SHA256 identifies data and the exact CLI binary; it is not a digital
signature, runtime dependency lock or proof that a solver evaluated the claimed
point correctly. A worker must associate the correct row ID with its result;
a malicious or faulty worker can mislabel a value. The same binary is required,
so cross-build/platform portability is not promised. No live GUI scheduling,
solver-receipt authentication, confidence intervals or production cluster
qualification are claimed.

Local tests: three Python contract tests passed using a mocked native design;
the native test was skipped because a full checkout/build was unavailable.
CTest registers the same suite with the actual built native CLI and analytic
two-output Morris/Sobol checks, including reverse-order arrival. Current-head
CI and the prerequisite PR #4 must pass before main integration.
