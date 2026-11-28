#!/bin/bash
# Live cloud status ticker + 15-minute stall watchdog for Phase 1 extraction.
#
# Runs in the background on the Runpod pod:
#   - Every 60s: records status JSON + checks whether progress (data GB, outputs, logs, phase) changed.
#   - Stall watchdog: if nothing changes for STALL_MIN minutes (default 15) while active, writes a final
#     alert to the Hugging Face README.md dashboard and stops the pod automatically.
#   - Live dashboard: pushes a clean rendered README.md to $HF_UPLOAD_REPO on every phase change and
#     every PUSH_EVERY_MIN minutes (default 5), viewable from any phone/browser while your Mac is closed.
#
# Usage:
#   bash scripts/runpod/extract_ticker.sh <start_epoch> <usd_per_hour>
set -uo pipefail

START_EPOCH=${1:-$(date +%s)}
RATE=${2:-0.89}
STALL_MIN=${STALL_MIN:-15}
PUSH_EVERY_MIN=${PUSH_EVERY_MIN:-5}
W=${W:-/workspace}
D=${D:-/root/data}
OUT=${OUT:-$W/curation_cache}
R=${R:-$W/extract_results}
LOG=${LOG:-$W/extract_progress.log}
N=$(cd "$(dirname "$0")/../.." && pwd)
HF_UPLOAD_REPO=${HF_UPLOAD_REPO:-}
UPLOAD_TOK=${HF_WRITE_TOKEN:-${HF_TOKEN:-}}

LAST_FP=""
LAST_CHANGE=$(date +%s)
LAST_PHASE=""
LAST_PUSH=0
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)

push_readme() {
  local status_badge="$1"
  local extra_note="${2:-}"
  [ -n "$HF_UPLOAD_REPO" ] || return 0
  [ -n "$UPLOAD_TOK" ] || return 0
  local now=$(date -u +%FT%TZ)
  local el=$(( $(date +%s) - START_EPOCH ))
  local el_min=$(( el / 60 ))
  local cost=$(awk -v s="$el" -v r="$RATE" 'BEGIN{printf "%.2f", s/3600*r}')
  local phase_now=$(cat "$W/extract_phase" 2>/dev/null || echo "starting")
  local data_gb=$(du -sb "$D" 2>/dev/null | awk '{printf "%.1f", $1/1e9}')
  local out_mb=$(du -sb "$OUT" 2>/dev/null | awk '{printf "%.1f", $1/1e6}')
  local gpu_line=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -1)
  local stall_sec=$(( $(date +%s) - LAST_CHANGE ))
  local chunks_p8=$(ls "$OUT"/.chunks_*p8-s0*/chunk_*.parquet 2>/dev/null | wc -l | tr -d ' ')
  local chunks_p4=$(ls "$OUT"/.chunks_*p4-nv512-s0*/chunk_*.parquet 2>/dev/null | wc -l | tr -d ' ')
  local files_table=$(ls -lh "$OUT"/*.parquet "$OUT"/*.npy 2>/dev/null | awk '{printf "| `%s` | %s |\n", $9, $5}' | sed "s|$OUT/||g")
  [ -n "$files_table" ] || files_table="| *(none merged yet)* | — |"
  local log_tail=$(tail -20 "$LOG" 2>/dev/null || echo "(no log yet)")
  local issues=$(tail -10 "$W/extract_issues.log" 2>/dev/null || echo "")

  cat > "$W/README.md" <<EOF
---
pretty_name: Nanobrain FOMO300K Curation Cache
---

# Nanobrain Phase 1 Extraction — Live Status

**Status:** \`${status_badge}\` · **Phase:** \`${phase_now}\` · **Updated (UTC):** \`${now}\`

| Metric | Value |
| :--- | :--- |
| **Pod / GPU** | \`${RUNPOD_POD_ID:-local}\` — ${GPU_NAME:-unknown} |
| **Elapsed / Est. Cost** | ${el_min} min (~\$${cost} @ \$${RATE}/h) |
| **Downloaded Data (\`/root/data\`)** | ${data_gb} GB / ~818 GB |
| **Output Cache Size** | ${out_mb} MB |
| **GPU Util / VRAM** | ${gpu_line:-n/a} |
| **Chunks Saved (25K/chunk)** | \`p8-s0\`: ${chunks_p8} · \`p4-nv512-s0\`: ${chunks_p4} |
| **Idle / Stall Timer** | $((stall_sec / 60))m $((stall_sec % 60))s / ${STALL_MIN}m watchdog |
${extra_note:+| **Note** | ${extra_note} |}

## Completed Artifacts in Cache

| File | Size |
| :--- | ---: |
${files_table}

## Recent Progress Log

\`\`\`text
${log_tail}
\`\`\`
EOF

  if [ -n "$issues" ]; then
    cat >> "$W/README.md" <<EOF

## Issues

\`\`\`text
${issues}
\`\`\`
EOF
  fi

  (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(
    path_or_fileobj='$W/README.md',
    path_in_repo='README.md',
    repo_id='$HF_UPLOAD_REPO',
    repo_type='dataset',
    commit_message='status: ${status_badge} (${phase_now})',
)
") >> "$R/ticker_upload.log" 2>&1 || true
}

if [ "${PUSH_ONCE:-0}" = 1 ]; then
  # Safety sweep: verify every final parquet/npy in $OUT is present on HF (retry any missing) before pod stops
  if [ -n "$HF_UPLOAD_REPO" ] && [ -n "$UPLOAD_TOK" ]; then
    (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python -c "
import pathlib, time
from huggingface_hub import HfApi
api = HfApi()
out = pathlib.Path('$OUT')
remote = set(api.list_repo_files('$HF_UPLOAD_REPO', repo_type='dataset'))
local_files = sorted([p for p in list(out.glob('*.parquet')) + list(out.glob('*.npy')) if not p.name.startswith('pf_')])
missing = [p for p in local_files if p.name not in remote]
for p in missing:
    for attempt in range(1, 4):
        try:
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id='$HF_UPLOAD_REPO', repo_type='dataset', commit_message=f'final verify upload {p.name}')
            print(f'Uploaded missing file: {p.name}')
            break
        except Exception as e:
            print(f'Retry {attempt} failed for {p.name}: {e}')
            time.sleep(attempt * 10)
remote_after = set(api.list_repo_files('$HF_UPLOAD_REPO', repo_type='dataset'))
verified = sum(1 for p in local_files if p.name in remote_after)
print(f'HF VERIFY: {verified}/{len(local_files)} final artifacts confirmed on $HF_UPLOAD_REPO')
") >> "$LOG" 2>&1 || true
    # Re-upload extract_progress.log so the HF VERIFY line is recorded on HF too
    (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python -c "
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj='$LOG', path_in_repo='logs/extract_progress.log', repo_id='$HF_UPLOAD_REPO', repo_type='dataset', commit_message='final verified progress log')
") >> "$R/ticker_upload.log" 2>&1 || true
  fi
  push_readme "${PUSH_BADGE:-DONE}" "${PUSH_NOTE:-}"
  exit 0
fi

while true; do
  now_s=$(date +%s)
  phase_now=$(cat "$W/extract_phase" 2>/dev/null || echo "starting")
  b_data=$(du -sb "$D" 2>/dev/null | cut -f1 || echo 0)
  b_out=$(du -sb "$OUT" 2>/dev/null | cut -f1 || echo 0)
  b_logs=$(du -sb "$R" 2>/dev/null | cut -f1 || echo 0)
  n_log_lines=$(wc -l < "$LOG" 2>/dev/null || echo 0)
  fp="${phase_now}|${b_data}|${b_out}|${b_logs}|${n_log_lines}"

  if [ "$fp" != "$LAST_FP" ]; then
    LAST_FP="$fp"
    LAST_CHANGE=$now_s
  fi

  stall_sec=$(( now_s - LAST_CHANGE ))
  el=$(( now_s - START_EPOCH ))
  cost=$(awk -v s="$el" -v r="$RATE" 'BEGIN{printf "%.2f", s/3600*r}')
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  printf '{"time":"%s","elapsed_min":%d,"phase":"%s","data_bytes":%s,"out_bytes":%s,"gpu":"%s","cost_usd":"%s","stall_sec":%d}\n' \
    "$(date -u +%FT%TZ)" $((el/60)) "$phase_now" "$b_data" "$b_out" "$gpu" "$cost" "$stall_sec" > "$W/status.json"

  # Push dashboard on phase change or every PUSH_EVERY_MIN minutes
  if [ "$phase_now" != "$LAST_PHASE" ] || [ $(( now_s - LAST_PUSH )) -ge $(( PUSH_EVERY_MIN * 60 )) ]; then
    LAST_PHASE="$phase_now"
    LAST_PUSH=$now_s
    badge="RUNNING"
    case "$phase_now" in
      done*) badge="DONE" ;;
      FAILED*) badge="FAILED" ;;
      smoke_passed_ready) badge="SMOKE PASSED (WAITING FOR FULL)" ;;
    esac
    push_readme "$badge"
    case "$phase_now" in
      done|done_with_issues|FAILED*) exit 0 ;;
    esac
  fi

  # 15-minute stall watchdog (active whenever not already finished)
  if [ "$stall_sec" -ge $(( STALL_MIN * 60 )) ]; then
    case "$phase_now" in
      done*|FAILED*) exit 0 ;;
      *)
        echo "$(date -u +%FT%TZ) ISSUE: STALL WATCHDOG — no progress for ${STALL_MIN} min in phase ${phase_now}" | tee -a "$LOG" >> "$W/extract_issues.log"
        echo "FAILED: stall watchdog (${STALL_MIN}m)" > "$W/extract_phase"
        push_readme "STOPPED (STALL WATCHDOG)" "No file/log/download change for ${STALL_MIN} min in phase ${phase_now}"
        bash "$N/scripts/runpod/stop.sh" "stall watchdog: no change for ${STALL_MIN}m in ${phase_now}"
        exit 1
        ;;
    esac
  fi

  sleep 60
done
