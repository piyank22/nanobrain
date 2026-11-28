#!/bin/bash
# Stop this pod (keeps the volume disk / network volume, releases the GPU).
#   bash stop.sh "reason"
# A reason starting with "failed" waits 15 min first, so someone can step in and fix the run:
#   touch $W/cancel_stop   # keeps the pod up
# Uses the pod's own RUNPOD_API_KEY, which may stop its own pod over GraphQL
# (runpodctl get pod and REST v1 return unauthorized with that key).
W=${W:-/workspace}
L=$W/progress.log
echo "$(date -u +%FT%TZ) stop requested: $1" >> $L
case "$1" in failed*)
  echo "$(date -u +%FT%TZ) HOLD: waiting 15 min for a fix before stopping (touch $W/cancel_stop to cancel)" >> $L
  for i in $(seq 90); do
    if [ -f $W/cancel_stop ]; then
      echo "$(date -u +%FT%TZ) stop cancelled for a fix" >> $L; rm -f $W/cancel_stop; exit 0
    fi
    sleep 10
  done;;
esac
curl -s -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -d '{"query":"mutation { podStop(input:{podId:\"'"$RUNPOD_POD_ID"'\"}) { id desiredStatus } }"}' \
  https://api.runpod.io/graphql >> $L 2>&1
