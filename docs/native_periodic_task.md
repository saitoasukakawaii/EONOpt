# EOPT-158D/E — native periodic task and audited GUI delivery

Use trusted local native executables and immutable inputs:

    python native_periodic_task.py preview --request request.json --runner /path/to/eonopt-periodic-json
    python native_periodic_task.py prepare --request request.json --runner /path/to/eonopt-periodic-json --root job --expected-task-sha256 APPROVED
    python native_periodic_task.py run --root job
    python native_periodic_task.py verify --root job

Preview/preparation call the driver's configuration preflight only (no
periodic orbit callbacks). Approval binds the exact request, binary,
controller source hashes, timeout and declared train/holdout reservation.
Prepare stages exact request bytes. One explicit attempt reserves the
full declared sum before invoking the native fit; no refund or retry in
the same root. Failed/interrupted jobs require a new approved task.
If execution returned a frozen result but algebra audit failed,
recover-audit can retry only the audit. Locks are never stolen.

The independent standard-library auditor reconstructs objective groups,
physical coordinate transform, prior rows, projected gradient,
data and augmented ranks (reorthogonalized pivoted MGS), covariance
inverse residual and physical scaling from the reported weighted rows.
It does not reconstruct the native physical orbit, adjoint or actual
callback launches. Its scope is intentionally narrower than a complete
physical validation. An audited nonstationary result is not a successful
MAP fit. Unsigned hashes are integrity checks on a trusted filesystem.

The native-periodic gui_view provider rechecks the stored algebra audit
with no native dispatch, retains the distinct qualification
native_report_algebra_audit and can be included in gui_workflow.
Verification uses archived bytes and does not require the binary to
still exist. It is not a network service or an actual graphical UI.
Registered injected controller tests and the actual native JSON
integration exercise the new path. Exact-head CI is still required.
