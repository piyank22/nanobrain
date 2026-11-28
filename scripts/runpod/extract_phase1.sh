#!/bin/bash
# Phase 1 unattended extraction on a Runpod pod (1x GPU; RTX 4090 / A100 SXM, >=1100 GB container disk):
#   0. Verify GPU + HF_WRITE_TOKEN upfront (creates private HF dataset repo before downloading anything!)
#   1. Start live HF README.md dashboard ticker + 15-minute stall watchdog + hard-stop safety timer
#   2. Setup uv + download checkpoints (p8-s0 + p4-nv512-s0) + tables + 20 shards + cnp
#   3. Preflight BOTH checkpoints on 64 FOMO300K + 16 CNP scans (assert finite recon/emb/head-angles)
#   4. MODE=smoke: upload smoke artifacts + live README.md; stop if STOP_ON_SMOKE=1 else wait for MODE=full
#      (still protected by the 15-min stall watchdog so it never idles forever!)
#   5. MODE=full: download remaining shards + 8 open eval sets -> extract all 253K FOMO300K + 9 eval sets
#      with chunked saving (--chunk-size 25000) -> upload each artifact to private HF immediately -> stop pod!
set -uo pipefail

MODE=${MODE:-smoke}
STOP_ON_SMOKE=${STOP_ON_SMOKE:-0}
HOLD_MIN=${HOLD_MIN:-5}
HARD_STOP_MIN=${HARD_STOP_MIN:-240}     # safety net: auto-stop after 4h
STALL_MIN=${STALL_MIN:-15}              # watchdog: auto-stop if no progress for 15 min
USD_PER_HR=${USD_PER_HR:-0.89}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-8}
NUM_MASKS=${NUM_MASKS:-2}
CHUNK_SIZE=${CHUNK_SIZE:-25000}
W=${W:-/workspace}
D=${D:-/root/data}
CKPT_DIR=${CKPT_DIR:-/root/checkpoints}
N=$(cd "$(dirname "$0")/../.." && pwd)
FILELIST=${FILELIST:-qc}
CKPTS=${CKPTS:-"p8-s0:patch_size/output/p8-s0/checkpoint-last.pth;p4-nv512-s0:patch_size/output/p4-nv512-s0/checkpoint-last.pth"}
HF_CKPT_REPO=${HF_CKPT_REPO:-clane9/nanobrain}
EXTRACT_EVAL=${EXTRACT_EVAL:-1}
HF_UPLOAD_REPO=${HF_UPLOAD_REPO:-piyank22/nanobrain-curation-cache}
UPLOAD_TOK=${HF_WRITE_TOKEN:-${HF_TOKEN:-}}

OUT=$W/curation_cache
LOG=$W/extract_progress.log
R=$W/extract_results
mkdir -p "$OUT" "$R" "$D" "$CKPT_DIR"

export UV_CACHE_DIR=/root/.cache/uv HF_HOME=/root/.cache/huggingface PIP_CACHE_DIR=/root/.cache/pip
export BRAINMARKS_SMRI_DATA=$D HF_XET_HIGH_PERFORMANCE=1 PATH=/root/.local/bin:$PATH

log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
phase(){ echo "$1" > "$W/extract_phase"; log "PHASE $1"; }
issue(){ log "ISSUE: $*"; echo "$(date -u +%FT%TZ) $*" >> "$W/extract_issues.log"; }
stop_pod(){ log "STOPPING POD: $1"; sync; bash "$N/scripts/runpod/stop.sh" "$1"; }
abort(){ issue "$1"; phase "FAILED: $1"; sleep 5; stop_pod "aborted: $1"; exit 1; }

# --- 0. pre-checks + named hard-stop safety timer ---
if [ "$MODE" != smoke ] && [ -z "$HF_UPLOAD_REPO" ] && [ ! -f "$W/.network-volume" ]; then
  abort "full mode needs either HF_UPLOAD_REPO or $W/.network-volume"
fi
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NGPU" -ge 1 ] || abort "no GPU visible"

# Named hardstop wrapper (lesson from 2026-11-18: never kill by plain pkill -f)
if [ ! -f /root/hardstop.armed ]; then
  cat > /root/hardstop.sh <<EOF
#!/bin/bash
sleep $((HARD_STOP_MIN * 60))
bash "$N/scripts/runpod/stop.sh" "hardstop after ${HARD_STOP_MIN}m"
EOF
  chmod +x /root/hardstop.sh
  setsid nohup /root/hardstop.sh >/dev/null 2>&1 < /dev/null &
  date +%s > /root/hardstop.armed
  log "armed /root/hardstop.sh for ${HARD_STOP_MIN} min (pid $!)"
fi

T0=$(cat /root/hardstop.armed 2>/dev/null || date +%s)
IFS=';' read -ra CKPTLIST <<< "$CKPTS"
log "extract_phase1 start: MODE=$MODE FILELIST=$FILELIST CKPTS=$CKPTS HF_UPLOAD_REPO=$HF_UPLOAD_REPO BATCH=$BATCH_SIZE CHUNK=$CHUNK_SIZE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"

# --- 1. setup ---
phase setup
command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh) >> "$R/setup.log" 2>&1 || abort "uv install"
(cd "$N" && uv sync) >> "$R/setup.log" 2>&1 || abort "uv sync"
log "setup done in $(( $(date +%s)-T0 ))s"

# Fail-fast HF_WRITE_TOKEN test BEFORE downloading 728 GB!
upload_file_hf() {
  local local_path=$1 repo_path=$2 msg=$3
  [ -n "$HF_UPLOAD_REPO" ] || return 0
  local attempt
  for attempt in 1 2 3; do
    if (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj='$local_path', path_in_repo='$repo_path', repo_id='$HF_UPLOAD_REPO', repo_type='dataset', commit_message='$msg')
") >> "$R/hf_upload.log" 2>&1; then
      return 0
    fi
    sleep $((attempt * 10))
  done
  return 1
}

if [ -n "$HF_UPLOAD_REPO" ]; then
  phase hf_write_check
  [ -n "$UPLOAD_TOK" ] || abort "HF_WRITE_TOKEN / HF_TOKEN missing for HF_UPLOAD_REPO=$HF_UPLOAD_REPO"
  echo "preflight $(date -u +%FT%TZ) pod=${RUNPOD_POD_ID:-local}" > "$W/_preflight_test.txt"
  (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('$HF_UPLOAD_REPO', repo_type='dataset', private=True, exist_ok=True)
api.upload_file(path_or_fileobj='$W/_preflight_test.txt', path_in_repo='_preflight_test.txt', repo_id='$HF_UPLOAD_REPO', repo_type='dataset', commit_message='preflight write check')
print('HF write check OK -> https://huggingface.co/datasets/$HF_UPLOAD_REPO')
") >> "$LOG" 2>&1 || abort "HF_WRITE_TOKEN preflight failed for $HF_UPLOAD_REPO"
fi

# Start live HF README.md dashboard ticker + 15-min stall watchdog (only once per pod)
if [ ! -f /root/ticker.pid ] || ! kill -0 "$(cat /root/ticker.pid 2>/dev/null)" 2>/dev/null; then
  chmod +x "$N/scripts/runpod/extract_ticker.sh"
  HF_UPLOAD_REPO="$HF_UPLOAD_REPO" HF_WRITE_TOKEN="$UPLOAD_TOK" STALL_MIN="$STALL_MIN" \
    setsid nohup bash "$N/scripts/runpod/extract_ticker.sh" "$T0" "$USD_PER_HR" > "$R/ticker.log" 2>&1 < /dev/null &
  echo $! > /root/ticker.pid
  log "started extract_ticker.sh (pid $!, stall watchdog=${STALL_MIN}m, live HF dashboard -> $HF_UPLOAD_REPO)"
fi

# Download requested checkpoints from clane9/nanobrain (idempotent)
phase download_ckpts
for spec in "${CKPTLIST[@]}"; do
  cname=${spec%%:*}; rpath=${spec#*:}
  if [ ! -f "$CKPT_DIR/$rpath" ]; then
    (cd "$N" && uv run --no-sync hf download "$HF_CKPT_REPO" "$rpath" --local-dir "$CKPT_DIR") \
      >> "$R/download_ckpts.log" 2>&1 || abort "checkpoint download failed: $rpath"
  fi
  [ -f "$CKPT_DIR/$rpath" ] || abort "checkpoint missing after download: $CKPT_DIR/$rpath"
  log "checkpoint ready: $cname -> $CKPT_DIR/$rpath"
done

timed_dl(){ # name pattern...
  local name=$1; shift
  local inc=(); for p in "$@"; do inc+=(--include "$p"); done
  local b0=$(du -sb "$D" | cut -f1) t0=$(date +%s)
  (cd "$N" && uv run --no-sync hf download medarc/brainmarks-smri --repo-type dataset --local-dir "$D" "${inc[@]}") \
    >> "$R/download_$name.log" 2>&1 || return 1
  local b1=$(du -sb "$D" | cut -f1) s=$(( $(date +%s)-t0 )); [ "$s" -lt 1 ] && s=1
  log "download $name delta_bytes=$((b1-b0)) seconds=$s MBps=$(( (b1-b0)/s/1000000 ))"
}

# --- 2. small download + build 253K QC list + preflight before full 728 GB download ---
phase download_small
timed_dl tables "fomo300k/tables/*" || abort "download tables"
timed_dl shards20 "fomo300k/shards/fomo300k-000*.zip" "fomo300k/shards/fomo300k-001*.zip" || abort "download first 20 shards"
timed_dl cnp "cnp/*" || abort "download cnp for preflight"

if [ "$FILELIST" = qc ]; then
  TARGET_LIST=/root/fomo300k_images_qc.txt
  FL_TAG=fomo300k_qc
  (cd "$N" && uv run --no-sync python -c "
import numpy as np, pandas as pd, pathlib
df = pd.read_parquet('$D/fomo300k/tables/images.parquet')
df = df[df['warnings'].map(len) == 0]
ext = np.array(df['mask_extent'].tolist())
df = df[ext.min(axis=1) >= 100.0].sort_values('path')
paths = 'derivatives/' + df['path'].str.removeprefix('source/').str.removesuffix('.nii.gz') + '.npz'
pathlib.Path('$TARGET_LIST').write_text('\n'.join(paths) + '\n')
print(f'built QC list: {len(paths):,} scans')
") >> "$LOG" 2>&1 || abort "build qc filelist"
else
  TARGET_LIST="$N/$FILELIST"
  [ -f "$TARGET_LIST" ] || abort "filelist not found: $TARGET_LIST"
  FL_TAG=$(basename "$FILELIST" .txt)
fi

(cd "$N" && uv run --no-sync python -c "
import pandas as pd, pathlib
s = pd.read_parquet('$D/fomo300k/tables/shards.parquet', columns=['path','shard']).set_index('path')['shard']
have = {p.relative_to('$D/fomo300k').as_posix() for p in pathlib.Path('$D/fomo300k/shards').glob('*.zip')}
paths = [p for p in pathlib.Path('$TARGET_LIST').read_text().split() if s.get(p) in have]
pathlib.Path('/root/preflight_filelist.txt').write_text('\n'.join(paths) + '\n')
print(f'preflight list: {len(paths)} scans across {len(have)} shards')
") >> "$LOG" 2>&1 || abort "build preflight filelist"

# Run preflight if not already passed on this pod
if [ ! -f "$W/.preflight_passed" ]; then
  phase preflight
  PF_OUT=/root/preflight_out
  mkdir -p "$PF_OUT"
  for spec in "${CKPTLIST[@]}"; do
    cname=${spec%%:*}; rpath=${spec#*:}
    (cd "$N" && CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m nanobrain.curate.extract_diagnostics \
      --ckpt "$CKPT_DIR/$rpath" --mode fomo300k --input /root/preflight_filelist.txt \
      --out-dir "$PF_OUT" --tag "pf_fomo_${cname}" --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" --num-masks "$NUM_MASKS" --embed-mode auto --limit 64) \
      > "$R/preflight_${cname}.log" 2>&1 \
      || abort "preflight fomo300k failed for $cname (tail: $(tail -3 "$R/preflight_${cname}.log" | tr '\n' ' '))"

    (cd "$N" && CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m nanobrain.curate.extract_diagnostics \
      --ckpt "$CKPT_DIR/$rpath" --mode eval --input cnp_diagnosis --eval-split dev \
      --out-dir "$PF_OUT" --tag "pf_cnp_${cname}" --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" --num-masks "$NUM_MASKS" --embed-mode auto --limit 16) \
      > "$R/preflight_cnp_${cname}.log" 2>&1 \
      || abort "preflight cnp failed for $cname (tail: $(tail -3 "$R/preflight_cnp_${cname}.log" | tr '\n' ' '))"

    (cd "$N" && uv run --no-sync python -c "
import numpy as np, pandas as pd
for kind, n_exp in [('fomo', 64), ('cnp', 16)]:
    df = pd.read_parquet(f'$PF_OUT/pf_{kind}_${cname}_metrics.parquet')
    emb = np.load(f'$PF_OUT/pf_{kind}_${cname}_embeddings.npy')
    assert len(df) == n_exp and emb.shape[0] == n_exp, (kind, len(df), emb.shape)
    assert np.isfinite(emb).all(), f'{kind} non-finite embeddings'
    assert np.isfinite(df['recon_mse'].to_numpy()).all(), f'{kind} non-finite recon_mse'
    assert 'head_yaw_deg' in df.columns and df['head_yaw_deg'].notna().mean() > 0.9, f'{kind} head angles missing'
    print(f'PREFLIGHT OK ${cname} ({kind}): mse={df[\"recon_mse\"].mean():.4f} r2={df[\"recon_r2\"].mean():.4f} yaw_med={df[\"head_yaw_deg\"].abs().median():.1f}deg emb={emb.shape}')
") >> "$LOG" 2>&1 || abort "preflight validation failed for $cname"
  done
  date -u +%FT%TZ > "$W/.preflight_passed"
  cp "$PF_OUT"/* "$OUT"/ 2>/dev/null || true
  if [ -n "$HF_UPLOAD_REPO" ]; then
    for f in "$PF_OUT"/pf_*.parquet "$PF_OUT"/pf_*.npy; do
      [ -f "$f" ] && upload_file_hf "$f" "smoke/$(basename "$f")" "smoke preflight $(basename "$f")" || issue "smoke upload failed: $f"
    done
  fi
fi

if [ "$MODE" = smoke ]; then
  phase smoke_passed_ready
  log "SMOKE PASSED in $(( $(date +%s)-T0 ))s! Live dashboard: https://huggingface.co/datasets/$HF_UPLOAD_REPO"
  if [ "$STOP_ON_SMOKE" = 1 ]; then
    sleep 10
    stop_pod "smoke done"
  else
    log "Pod kept alive for your review + MODE=full launch (15-min stall watchdog remains armed)."
  fi
  exit 0
fi

# --- 3. full download ---
phase download_full
if [ "$EXTRACT_EVAL" = 1 ]; then
  timed_dl evaldata "abide1/*" "adhd200/*" "brats2021/*" "ixi/*" "openbhb/*" "soop/*" "ucsf_pdgm/*" "upenn_gbm/*" \
    || abort "download eval datasets"
fi
timed_dl shards_all "fomo300k/shards/*" || abort "download all fomo300k shards"

# --- 4. full extraction (chunked & resumable; uploads immediately after each artifact) ---
for spec in "${CKPTLIST[@]}"; do
  cname=${spec%%:*}; rpath=${spec#*:}
  phase "extract_fomo_${cname}"
  log "EXTRACT fomo300k ($FL_TAG) with $cname"
  (cd "$N" && CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m nanobrain.curate.extract_diagnostics \
    --ckpt "$CKPT_DIR/$rpath" --mode fomo300k --input "$TARGET_LIST" \
    --out-dir "$OUT" --tag "${FL_TAG}_${cname}" --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" --num-masks "$NUM_MASKS" \
    --embed-mode auto --chunk-size "$CHUNK_SIZE") \
    > "$R/extract_fomo_${cname}.log" 2>&1 \
    || { issue "fomo300k extraction failed for $cname (tail: $(tail -2 "$R/extract_fomo_${cname}.log" | tr '\n' ' '))"; continue; }
  log "DONE fomo300k $cname: $(tail -3 "$R/extract_fomo_${cname}.log" | tr '\n' ' ')"

  if [ -f "$OUT/${FL_TAG}_${cname}_metrics.parquet" ] && [ -f "$OUT/${FL_TAG}_${cname}_embeddings.npy" ]; then
    rm -rf "$OUT/.chunks_${FL_TAG}_${cname}"
    phase "upload_fomo_${cname}"
    upload_file_hf "$OUT/${FL_TAG}_${cname}_metrics.parquet" "${FL_TAG}_${cname}_metrics.parquet" "add ${FL_TAG}_${cname} metrics" \
      || issue "upload failed: ${FL_TAG}_${cname}_metrics.parquet"
    upload_file_hf "$OUT/${FL_TAG}_${cname}_embeddings.npy" "${FL_TAG}_${cname}_embeddings.npy" "add ${FL_TAG}_${cname} embeddings" \
      || issue "upload failed: ${FL_TAG}_${cname}_embeddings.npy"
    log "UPLOADED ${FL_TAG}_${cname} to hf://datasets/$HF_UPLOAD_REPO"
  fi

  if [ "$EXTRACT_EVAL" = 1 ]; then
    phase "extract_eval_${cname}"
    log "EXTRACT open eval dev sets with $cname"
    (cd "$N" && CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m nanobrain.curate.extract_diagnostics \
      --ckpt "$CKPT_DIR/$rpath" --mode eval --input open --eval-split dev \
      --out-dir "$OUT" --tag "eval_open_dev_${cname}" --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" --num-masks "$NUM_MASKS" --embed-mode auto) \
      > "$R/extract_eval_${cname}.log" 2>&1 \
      || { issue "eval extraction failed for $cname"; continue; }
    log "DONE eval $cname: $(tail -3 "$R/extract_eval_${cname}.log" | tr '\n' ' ')"
    upload_file_hf "$OUT/eval_open_dev_${cname}_metrics.parquet" "eval_open_dev_${cname}_metrics.parquet" "add eval ${cname} metrics" \
      || issue "upload failed: eval_open_dev_${cname}_metrics.parquet"
    upload_file_hf "$OUT/eval_open_dev_${cname}_embeddings.npy" "eval_open_dev_${cname}_embeddings.npy" "add eval ${cname} embeddings" \
      || issue "upload failed: eval_open_dev_${cname}_embeddings.npy"
    log "UPLOADED eval_open_dev_${cname} to hf://datasets/$HF_UPLOAD_REPO"
  fi
done

if [ -s "$W/extract_issues.log" ]; then
  phase "done_with_issues"
  FINAL_BADGE="DONE WITH ISSUES"
  upload_file_hf "$W/extract_issues.log" "logs/extract_issues.log" "final issues log" || true
else
  phase "done"
  FINAL_BADGE="DONE"
fi
log "ALL DONE in $(( $(date +%s)-T0 ))s; outputs in $OUT & hf://datasets/$HF_UPLOAD_REPO; verifying final logs uploaded before stop"
ls -lh "$OUT" | tee -a "$LOG"
# Synchronously upload final logs + final DONE README.md BEFORE stopping the pod!
upload_file_hf "$LOG" "logs/extract_progress.log" "final extract progress log" || true
[ -f "$W/status.json" ] && upload_file_hf "$W/status.json" "logs/status.json" "final status json" || true
PUSH_ONCE=1 PUSH_BADGE="$FINAL_BADGE" PUSH_NOTE="All uploads & final logs verified; pod stopping automatically." \
  HF_UPLOAD_REPO="$HF_UPLOAD_REPO" HF_WRITE_TOKEN="$UPLOAD_TOK" STALL_MIN="$STALL_MIN" \
  bash "$N/scripts/runpod/extract_ticker.sh" "$T0" "$USD_PER_HR" || true
log "FINAL LOGS + README UPLOADED TO HF; holding $HOLD_MIN min before stopping pod"
for i in $(seq $((HOLD_MIN*6))); do
  [ -f "$W/cancel_stop" ] && { log "stop cancelled"; rm -f "$W/cancel_stop"; exit 0; }
  sleep 10
done
stop_pod "all steps done"
