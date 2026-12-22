#!/bin/bash
# Terminate (default) or stop this pod so neither GPU nor idle container disk keeps billing.
#   bash scripts/runpod/stop.sh "reason"
# Env vars:
#   TERMINATE=1 (default): DELETE pod completely after sync/logs upload ($0/hr GPU + $0/hr disk).
#   TERMINATE=0:           stop only (releases GPU billing, keeps disk until manually terminated).
#   FAIL_HOLD_MIN=5:       hold before cleanup on reasons starting with "failed" (0 for unattended).
W=${W:-/workspace}
L=$W/progress.log
FAIL_HOLD_MIN=${FAIL_HOLD_MIN:-5}
TERMINATE=${TERMINATE:-1}
echo "$(date -u +%FT%TZ) cleanup requested (TERMINATE=$TERMINATE): $1" >> "$L"
case "$1" in failed*)
  if [ "$FAIL_HOLD_MIN" -gt 0 ]; then
    echo "$(date -u +%FT%TZ) HOLD: waiting ${FAIL_HOLD_MIN} min before cleanup (touch $W/cancel_stop to keep up)" >> "$L"
    for i in $(seq $((FAIL_HOLD_MIN * 6))); do
      if [ -f "$W/cancel_stop" ]; then
        echo "$(date -u +%FT%TZ) cleanup cancelled" >> "$L"; rm -f "$W/cancel_stop"; exit 0
      fi
      sleep 10
    done
  fi;;
esac
if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  if [ "$TERMINATE" = "1" ]; then
    # Primary: Runpod REST v2 DELETE (terminates pod -> $0 GPU + $0 disk)
    HTTP=$(curl -s -o /tmp/rp_cleanup.out -w '%{http_code}' -X DELETE \
      -H "Authorization: Bearer $RUNPOD_API_KEY" \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" 2>>"$L")
    echo "$(date -u +%FT%TZ) REST v2 DELETE HTTP=$HTTP $(cat /tmp/rp_cleanup.out 2>/dev/null)" >> "$L"
    if [ "$HTTP" != "200" ] && [ "$HTTP" != "202" ] && [ "$HTTP" != "204" ]; then
      # Fallback 1: GraphQL podTerminate
      curl -s -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" \
        -d '{"query":"mutation { podTerminate(input:{podId:\"'"$RUNPOD_POD_ID"'\"}) }"}' \
        https://api.runpod.io/graphql >> "$L" 2>&1
      echo "" >> "$L"
      # Fallback 2: REST v2 stop (in case key lacks terminate scope)
      curl -s -X POST -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" \
        -d '{"action":"stop"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" >> "$L" 2>&1
      echo "" >> "$L"
    fi
  else
    HTTP=$(curl -s -o /tmp/rp_cleanup.out -w '%{http_code}' -X POST \
      -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" \
      -d '{"action":"stop"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" 2>>"$L")
    echo "$(date -u +%FT%TZ) REST v2 stop HTTP=$HTTP $(cat /tmp/rp_cleanup.out 2>/dev/null)" >> "$L"
    if [ "$HTTP" != "200" ] && [ "$HTTP" != "202" ] && [ "$HTTP" != "204" ]; then
      curl -s -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" \
        -d '{"query":"mutation { podStop(input:{podId:\"'"$RUNPOD_POD_ID"'\"}) { id desiredStatus } }"}' \
        https://api.runpod.io/graphql >> "$L" 2>&1
      echo "" >> "$L"
    fi
  fi
fi
