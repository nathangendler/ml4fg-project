# Final inference client recovery

The first fold 2 `main_reg` inference stopped after its local Modal 1.5.3
client raised `'Connection' object has no attribute '_transport'`. The remote
validation replay passed, but no test predictions or metadata were published.
The stopped application and archived partial validation are recorded separately
in this directory; this client recovery does not authorize or launch another
inference call.

The installed grpclib 0.4.9 connection can close after an unanswered keepalive
and delete `_transport` before the channel's handler receives `connection_lost`.
Its channel predicate then treats the closed connection as connected. This is
the exact exception reproduced in
[upstream grpclib PR 219](https://github.com/vmagamedov/grpclib/pull/219).
The failed historical CLI did not retain a full traceback, so this keepalive
trigger is a supported diagnosis, not a proven reconstruction of that call.

Released Modal 1.6.4 fixes this case in its `ModalChannel._connected` override:
it also requires that the connection is not closing. The underlying grpclib
version remains 0.4.9. This recovery installs that published release in a
separate Python 3.12.14 environment; no handwritten dependency patch is applied.
The official release is listed in the
[Modal release notes](https://modal.com/docs/sdk/py/releases).

The isolated executable is:

```text
/home/davidx/Downloads/ml4fg-project/data/recovery_reports/modal-cli-recovery-env/bin/modal
```

The existing detached wrapper can select it through `ML4FG_MODAL_CLI`.
`MODAL_TRACEBACK=1` should accompany any separately authorized retry so future
client failures retain a complete traceback. No retry is automatic.

Evidence in `provenance/`:

- `client-regression.py` and `client-regression.json` reproduce the exact
  unpatched exception using a real grpclib connection and a local transport
  fixture, then verify that the released Modal client reconnects. They also
  verify open-connection reuse and ordinary disconnection handling. The test
  makes no network calls.
- `client-install-report.json` records downloaded wheel identities and hashes;
  `client-requirements.txt` pins all installed environment packages.
- `client-validation.json` records the installed versions, source hashes,
  dependency consistency check, regression result, and read-only authentication
  checks. `client-apps.json` and `client-volumes.json` preserve those listings.

The project `.venv`, system packages, frozen scientific source, inference
driver, image package pins, and Modal image-builder settings are unchanged.
Read-only listings create no compute jobs. A passed local regression and auth
check resolve this known client defect; they do not guarantee that a later
network connection cannot fail for another reason.

## Admitted continuation

The separate `plan.json` binds the failed journal, ledger, frozen selection,
original logs, preserved partial validation, stopped-app/output-absence proof,
fresh pricing, fixed client and continuation source by SHA-256. Read-only
admission and all 25 recovery guard tests passed; see `verification.json`.
The continuation launched at 02:04 UTC on December 1 with idle/sleep inhibition
and a six-hour outer limit (`launch.json`). Its current state is in `status.json`
and the canonical replication `finalization.json`.

It retains the failed call's full $0.3141988 liability, reserves one separate
900-second retry, then uses the five untouched original reservations. Original
fold-1 models are never reinferred. The existing finalizer helpers collect and
verify outputs; local scoring, two complete bootstrap passes and owned-volume
cleanup follow. The failed attempt remains in hash-linked history, separately
from the six effective inference records. Any subsequent failure stops this
continuation for explicit reconciliation. No final result is claimed at launch.
