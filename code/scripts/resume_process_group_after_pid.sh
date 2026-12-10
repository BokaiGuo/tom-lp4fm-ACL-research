#!/usr/bin/env bash
set -euo pipefail

WAIT_FOR_PID="${WAIT_FOR_PID:?set WAIT_FOR_PID to the foreground/repair queue pid}"
RESUME_PGID="${RESUME_PGID:?set RESUME_PGID to the stopped process group id}"
POLL_SECONDS="${POLL_SECONDS:-300}"

echo "resume monitor started at $(date -Is)"
echo "wait_for_pid=$WAIT_FOR_PID"
echo "resume_pgid=$RESUME_PGID"
echo "poll_seconds=$POLL_SECONDS"

while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do
  echo "waiting_for_pid=$WAIT_FOR_PID at $(date -Is)"
  sleep "$POLL_SECONDS"
done

echo "wait_for_pid=$WAIT_FOR_PID exited at $(date -Is)"
if kill -0 "-$RESUME_PGID" 2>/dev/null; then
  echo "resuming_process_group=$RESUME_PGID at $(date -Is)"
  kill -CONT "-$RESUME_PGID"
else
  echo "process_group=$RESUME_PGID is no longer alive; nothing to resume"
fi

echo "resume monitor finished at $(date -Is)"
