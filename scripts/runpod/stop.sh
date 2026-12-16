#!/bin/bash
# Stop this pod (releases the GPU billing immediately).
#   bash scripts/runpod/stop.sh "reason"
# A reason starting with "failed" waits FAIL_HOLD_MIN (default 5 min, 0 for unattended) unless cancelled.
W=${W:-/workspace}
L=$W/progress.log
FAIL_HOLD_MIN=${FAIL_HOLD_MIN:-5}
echo "$(date -u +%FT%TZ) stop requested: $1" >> "$L"
case "$1" in failed*)
  if [ "$FAIL_HOLD_MIN" -gt 0 ]; then
    echo "$(date -u +%FT%TZ) HOLD: waiting ${FAIL_HOLD_MIN} min before stopping (touch $W/cancel_stop to keep up)" >> "$L"
    for i in $(seq $((FAIL_HOLD_MIN * 6))); do
      if [ -f "$W/cancel_stop" ]; then
        echo "$(date -u +%FT%TZ) stop cancelled" >> "$L"; rm -f "$W/cancel_stop"; exit 0
      fi
      sleep 10
    done
  fi;;
esac
if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  curl -s -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d '{"query":"mutation { podStop(input:{podId:\"'"$RUNPOD_POD_ID"'\"}) { id desiredStatus } }"}' \
    https://api.runpod.io/graphql >> "$L" 2>&1
  echo "" >> "$L"
fi
