#!/bin/sh
# Keep bounded remote calls alive across local disconnects; collection still
# waits for completion and failures stop the queue. No deployment or retries.
# https://modal.com/docs/cli/latest/run (checked 2026-11-30)
set -eu
modal_cli=${ML4FG_MODAL_CLI:-modal}
if [ "${1-}" = run ]; then
    shift
    exec "$modal_cli" run --detach "$@"
fi
exec "$modal_cli" "$@"
