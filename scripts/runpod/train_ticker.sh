#!/bin/bash
# Live Hugging Face dashboard + stall watchdog for unattended nanobrain training on Runpod.
#
# Runs in the background on the pod (survives closing your Mac completely):
#   - Every 60s: updates $W/status.json and checks progress fingerprint (data GB, logs, output files, phase).
#   - Every PUSH_EVERY_MIN (default 5) and on every phase change: pushes a clean rendered dashboard
#     to $HF_UPLOAD_REPO (README.md), viewable from any phone or browser.
#   - Stall watchdog: if nothing changes for STALL_MIN minutes (default 20) while active, pushes an
#     alert to Hugging Face and stops the pod automatically via stop.sh.
#
# Usage:
#   bash scripts/runpod/train_ticker.sh <start_epoch> <usd_per_hour>
set -uo pipefail

START_EPOCH=${1:-$(date +%s)}
RATE=${2:-4.39}
STALL_MIN=${STALL_MIN:-20}
PUSH_EVERY_MIN=${PUSH_EVERY_MIN:-5}
W=${W:-/workspace}
D=${D:-/root/data}
OUT=${OUT:-$W/output}
R=${R:-$W/results}
LOG=${LOG:-$W/progress.log}
N=$(cd "$(dirname "$0")/../.." && pwd)
HF_UPLOAD_REPO=${HF_UPLOAD_REPO:-piyank22/nanobrain-curation-cache}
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
  local phase_now=$(cat "$W/phase" 2>/dev/null || echo "starting")
  local data_gb=$(du -sb "$D" 2>/dev/null | awk '{printf "%.1f", $1/1e9}')
  local gpu_line=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -1)
  local stall_sec=$(( $(date +%s) - LAST_CHANGE ))
  local latest_train=$(ls -t "$R"/*/train.log 2>/dev/null | head -1)
  local train_line=""
  if [ -n "$latest_train" ]; then
    train_line=$(grep -oE '(Epoch:|\[ *[0-9]+/[0-9]+\]|step [0-9]+).*' "$latest_train" 2>/dev/null | tail -1 | cut -c1-140)
  fi
  [ -n "$train_line" ] || train_line="(not training yet)"

  local scores_table
  scores_table=$(python3 - "$OUT" "$R" <<'PY' 2>/dev/null
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
res = pathlib.Path(sys.argv[2])
rows = []
for agg in sorted(out.glob("*/eval/aggregate.json")):
    run = agg.parent.parent.name
    try:
        s = json.loads(agg.read_text()).get("summary", {})
        op = s.get("open", {}).get("score")
        adhd = s.get("adhd_diagnosis", {}).get("score")
        no_adhd = None
        if op is not None and adhd is not None:
            no_adhd = (11 * op - adhd) / 10.0
        seg = s.get("segmentation", {}).get("score") or s.get("brats_whole_tumor", {}).get("score")
        age = s.get("age", {}).get("score") or s.get("ixi_age", {}).get("score")
        cls = s.get("classification", {}).get("score")
        sub_log = res / run / "submit.log"
        url = "—"
        if sub_log.exists():
            import re
            m = re.findall(r"https://labless\.dev/runs/[A-Za-z0-9_]+", sub_log.read_text())
            if m:
                url = m[-1]
        fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "—"
        rows.append(f"| `{run}` | **{fmt(op)}** | {fmt(no_adhd)} | {fmt(adhd)} | {url} |")
    except Exception:
        pass
print("\n".join(rows) if rows else "| *(no eval completed yet)* | — | — | — | — |")
PY
)
  local log_tail=$(tail -25 "$LOG" 2>/dev/null || echo "(no log yet)")
  local issues=$(tail -10 "$W/issues.log" 2>/dev/null || echo "")

  cat > "$W/README.md" <<EOF
---
pretty_name: Nanobrain FOMO300K Curation — Live Training Dashboard
---

# Nanobrain \`r22_vitl_reg4\` Curation Runs — Live Status

**Status:** \`${status_badge}\` · **Phase:** \`${phase_now}\` · **Updated (UTC):** \`${now}\`

| Metric | Value |
| :--- | :--- |
| **Pod / GPU** | \`${RUNPOD_POD_ID:-local}\` — ${GPU_NAME:-unknown} |
| **Elapsed / Est. Cost** | ${el_min} min (~\$${cost} @ \$${RATE}/h) |
| **Downloaded Data (\`/root/data\`)** | ${data_gb} GB / ~818 GB |
| **GPU Util / VRAM** | ${gpu_line:-n/a} |
| **Latest Train Line** | \`${train_line}\` |
| **Idle / Stall Timer** | $((stall_sec / 60))m $((stall_sec % 60))s / ${STALL_MIN}m watchdog |
${extra_note:+| **Note** | ${extra_note} |}

## Completed Run Scores (Reference: \`r22_vitl_reg4\` seed 213 = **0.6263** open / **0.6616** noADHD)

| Run | Open Score | noADHD | ADHD | Labless |
| :--- | ---: | ---: | ---: | :--- |
${scores_table}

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
HfApi().upload_file(
    path_or_fileobj='$W/README.md',
    path_in_repo='README.md',
    repo_id='$HF_UPLOAD_REPO',
    repo_type='dataset',
    commit_message='train status: ${status_badge} (${phase_now})',
)
") >> "$R/ticker_upload.log" 2>&1 || true
}

if [ "${PUSH_ONCE:-0}" = 1 ]; then
  push_readme "${PUSH_BADGE:-DONE}" "${PUSH_NOTE:-}"
  exit 0
fi

while true; do
  now_s=$(date +%s)
  phase_now=$(cat "$W/phase" 2>/dev/null || echo "starting")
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

  if [ "$phase_now" != "$LAST_PHASE" ] || [ $(( now_s - LAST_PUSH )) -ge $(( PUSH_EVERY_MIN * 60 )) ]; then
    LAST_PHASE="$phase_now"
    LAST_PUSH=$now_s
    badge="RUNNING"
    case "$phase_now" in
      done*) badge="DONE" ;;
      FAILED*) badge="FAILED" ;;
      STEP_A_READY*) badge="STEP A READY — REVIEW AUDIT" ;;
      smoke_passed_ready) badge="SMOKE PASSED (READY FOR FULL)" ;;
    esac
    push_readme "$badge"
    case "$phase_now" in
      done*|FAILED*) exit 0 ;;
    esac
  fi

  if [ "$stall_sec" -ge $(( STALL_MIN * 60 )) ]; then
    case "$phase_now" in
      done*|FAILED*|STEP_A_READY*|smoke_passed_ready) ;;
      *)
        echo "$(date -u +%FT%TZ) ISSUE: STALL WATCHDOG — no progress for ${STALL_MIN} min in phase ${phase_now}" | tee -a "$LOG" >> "$W/issues.log"
        echo "FAILED: stall watchdog (${STALL_MIN}m)" > "$W/phase"
        push_readme "STOPPED (STALL WATCHDOG)" "No file/log/download change for ${STALL_MIN} min in phase ${phase_now}"
        FAIL_HOLD_MIN=0 bash "$N/scripts/runpod/stop.sh" "stall watchdog: no change for ${STALL_MIN}m in ${phase_now}"
        exit 1
        ;;
    esac
  fi

  sleep 60
done
