#!/bin/bash
# Unattended Runpod session for r22_vitl_reg4 curation experiments (ViT-MAE-L/8).
# Works in fast EU data centers (e.g. EUR-IS-3) WITHOUT needing a US-NE-1 network volume:
#   - Live dashboard + 20-min stall watchdog pushes README.md to HF every 5 min (phone-viewable).
#   - Every run's config, logs, summary.json, eval/aggregate.json, and labless_submission.json
#     are uploaded to $HF_UPLOAD_REPO under runs/$SESSION_TAG/<run_name>/.
#   - Auto-stops the pod on finish (or failure) + named /root/hardstop.sh backstop.
#
# Usage:
#   # 1. Smoke test (~5 min, verifies SemDeDup 0.98 filelist + D4 weights + ViT-L natinit + eval):
#   MODE=smoke bash scripts/runpod/session_r22.sh
#
#   # 2. Full unattended 2-experiment session (close your Mac right after starting!):
#   MODE=full SUBMIT=1 HF_UPLOAD_REPO=piyank22/nanobrain-curation-cache \
#     RUNS="r22-ss98-s213:config_r22_ss98.yaml;r22-d4-ss98-s213:config_r22_d4_ss98.yaml" \
#     bash scripts/runpod/session_r22.sh
set -uo pipefail

MODE=${MODE:-smoke}
SUBMIT=${SUBMIT:-0}
NCPU=${NCPU:-16}
RATE=${RATE:-4.39}
HARDSTOP_HOURS=${HARDSTOP_HOURS:-5}
HOLD_MIN=${HOLD_MIN:-5}
W=${W:-/workspace}
D=${D:-/root/data}
P=${P:-/root/pretrained/facebook_vit-mae-large}
N=$(cd "$(dirname "$0")/../.." && pwd)
RUNS=${RUNS:-r22-ss98-s213:config_r22_ss98.yaml;r22-d4-ss98-s213:config_r22_d4_ss98.yaml}
HF_UPLOAD_REPO=${HF_UPLOAD_REPO:-piyank22/nanobrain-curation-cache}
UPLOAD_TOK=${HF_WRITE_TOKEN:-${HF_TOKEN:-}}
SESSION_TAG=${SESSION_TAG:-r22_curate_$(date -u +%Y%m%d)}

OUT=$W/output
R=$W/results
LOG=$W/progress.log
mkdir -p "$OUT" "$R" "$D" /root/.cache/nanobrain

export UV_CACHE_DIR=/root/.cache/uv HF_HOME=/root/.cache/huggingface PIP_CACHE_DIR=/root/.cache/pip
export BRAINMARKS_SMRI_DATA=$D HF_XET_HIGH_PERFORMANCE=1 PATH=/root/.local/bin:$PATH
export W D OUT R LOG HF_UPLOAD_REPO

log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
phase(){ echo "$1" > "$W/phase"; log "PHASE $1"; }
issue(){ log "ISSUE: $*"; echo "$(date -u +%FT%TZ) $*" >> "$W/issues.log"; }
push_now(){ PUSH_ONCE=1 PUSH_BADGE="$1" PUSH_NOTE="${2:-}" bash "$N/scripts/runpod/train_ticker.sh" "$T0" "$RATE"; }
stop_pod(){ log "STOPPING POD: $1"; sync; FAIL_HOLD_MIN=0 bash "$N/scripts/runpod/stop.sh" "$1"; }
abort(){
  issue "$1"
  phase "FAILED: $1"
  declare -F upload_run_to_hf >/dev/null && [ -n "${NAME:-}" ] && upload_run_to_hf "$NAME" || true
  push_now "FAILED" "$1"
  stop_pod "failed: $1"
  exit 1
}

T0=$(date +%s)

# --- 0. Named hard-stop backstop (Lesson 2026-11-18: never pgrep -f plain string) ---
cat > /root/hardstop.sh <<'HS'
#!/bin/bash
TARGET=$1
SCRIPT_STOP=$2
while [ "$(date +%s)" -lt "$TARGET" ]; do sleep 30; done
FAIL_HOLD_MIN=0 bash "$SCRIPT_STOP" "hardstop timer reached"
HS
chmod +x /root/hardstop.sh
HARDSTOP_EPOCH=$(( T0 + HARDSTOP_HOURS * 3600 ))
if ! ps -ef | grep -q '[h]ardstop.sh'; then
  nohup bash /root/hardstop.sh "$HARDSTOP_EPOCH" "$N/scripts/runpod/stop.sh" >/dev/null 2>&1 &
  log "armed /root/hardstop.sh at $(date -u -d "@$HARDSTOP_EPOCH" +%FT%TZ 2>/dev/null || echo "+${HARDSTOP_HOURS}h")"
fi

# Start live HF dashboard + 20-min stall watchdog
if ! ps -ef | grep -q '[t]rain_ticker.sh'; then
  nohup bash "$N/scripts/runpod/train_ticker.sh" "$T0" "$RATE" >/dev/null 2>&1 &
  log "started train_ticker.sh (HF dashboard -> ${HF_UPLOAD_REPO}, rate=\$${RATE}/h)"
fi

# Optional: hydrate Labless token from LABLESS_TOKEN env var (never written to git)
if [ -n "${LABLESS_TOKEN:-}" ] && [ ! -f /root/.cache/nanobrain/labless_token.json ]; then
  python3 -c 'import json, os, pathlib; p = pathlib.Path("/root/.cache/nanobrain/labless_token.json"); p.write_text(json.dumps({"access_token": os.environ["LABLESS_TOKEN"]})); p.chmod(0o600)'
  log "hydrated Labless token from environment"
fi

labless_ok(){
  python3 - <<'PY' 2>/dev/null
import json, pathlib, sys, urllib.request
p = pathlib.Path.home() / ".cache" / "nanobrain" / "labless_token.json"
if not p.exists(): sys.exit(1)
tok = json.loads(p.read_text())["access_token"]
req = urllib.request.Request("https://api.labless.dev/api/auth/github/me",
                             headers={"Authorization": f"Bearer {tok}", "Accept": "application/json",
                                      "User-Agent": "nanobrain-submit/0.1"})
with urllib.request.urlopen(req, timeout=30) as r:
    print(json.loads(r.read())["login"])
PY
}

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NGPU" -ge 1 ] || abort "no GPU visible"
if [ "$MODE" = full ] && [ "$SUBMIT" = 1 ]; then
  phase "login_check"
  who=$(labless_ok) || abort "labless login missing (run: cd $N && uv run --no-sync python scripts/submit.py --login-only, or set LABLESS_TOKEN)"
  log "labless login OK: $who"
fi

GIT="$(cd "$N" && git rev-parse --abbrev-ref HEAD) @ $(cd "$N" && git rev-parse --short HEAD)"
[ -z "$(cd "$N" && git status --porcelain)" ] || issue "repo dirty: $(cd "$N" && git status --porcelain | head -3 | tr '\n' ' ')"
log "MODE=$MODE SUBMIT=$SUBMIT code=$GIT runs=$RUNS GPUs=$NGPU"

# --- 1. Setup & pretrained ViT-MAE-Large weights ---
phase setup
command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh) >> "$R/setup.log" 2>&1 || abort "setup: uv install"
(cd "$N" && uv sync) >> "$R/setup.log" 2>&1 || abort "setup: uv sync"
(cd "$N" && git checkout -- uv.lock 2>/dev/null || true)
echo "BRAINMARKS_SMRI_DATA=$D" > "$N/.env"
if [ ! -f "$P/model.safetensors" ]; then
  (cd "$N" && uv run --no-sync hf download facebook/vit-mae-large pytorch_model.bin config.json --local-dir "$P" \
    && uv run --no-sync python -c "import torch; from safetensors.torch import save_file; sd = torch.load('$P/pytorch_model.bin', map_location='cpu', weights_only=True); save_file({k: v.contiguous() for k, v in sd.items()}, '$P/model.safetensors')") \
    >> "$R/setup.log" 2>&1 || abort "setup: facebook/vit-mae-large weights"
fi
[ -f "$P/model.safetensors" ] || abort "setup: $P/model.safetensors missing after conversion"
log "setup done in $(( $(date +%s)-T0 ))s (torch $(cd "$N" && uv run --no-sync python -c 'import torch;print(torch.__version__)'))"

# --- 2. Download data ---
timed_dl(){
  local name=$1; shift
  local inc=(); for pat in "$@"; do inc+=(--include "$pat"); done
  local b0=$(du -sb "$D" | cut -f1) t0=$(date +%s)
  (cd "$N" && uv run --no-sync hf download medarc/brainmarks-smri --repo-type dataset --local-dir "$D" "${inc[@]}") \
    >> "$R/download_${name}.log" 2>&1 || return 1
  local b1=$(du -sb "$D" | cut -f1) s=$(( $(date +%s)-t0 )); [ "$s" -lt 1 ] && s=1
  log "download $name bytes=$((b1-b0)) seconds=$s MBps=$(( (b1-b0)/s/1000000 ))"
}

phase download
timed_dl tables "fomo300k/tables/*" || abort "download: tables"
if [ "$MODE" = smoke ]; then
  timed_dl shards20 "fomo300k/shards/fomo300k-000*.zip" "fomo300k/shards/fomo300k-001*.zip" || abort "download: shards20"
  timed_dl eval_ixi "ixi/*" || abort "download: eval_ixi"
else
  timed_dl shards_all "fomo300k/shards/*" || abort "download: shards_all"
  timed_dl eval_all "abide1/*" "adhd200/*" "brats2021/*" "cnp/*" "ixi/*" "openbhb/*" "soop/*" "ucsf_pdgm/*" "upenn_gbm/*" \
    || abort "download: eval_all"
fi

# Helper: pick N least-busy allowed CPU cores
pick_cpus(){
  python3 - "$1" <<'PY'
import os, sys, time
n = int(sys.argv[1])
def snap():
    out = {}
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3:4].isdigit():
            p = line.split()
            c = int(p[0][3:])
            v = [int(x) for x in p[1:]]
            out[c] = (v[3] + (v[4] if len(v) > 4 else 0), sum(v))
    return out
allowed = sorted(os.sched_getaffinity(0))
s1 = snap(); time.sleep(2); s2 = snap()
ranked = sorted(allowed, key=lambda c: (s2[c][0]-s1[c][0]) / max(1, s2[c][1]-s1[c][1]), reverse=True)
print(",".join(str(c) for c in sorted(ranked[:min(n, len(ranked))])))
PY
}

upload_run_to_hf(){
  local run_name=$1
  [ -n "$HF_UPLOAD_REPO" ] && [ -n "$UPLOAD_TOK" ] || return 0
  (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python - "$run_name" "$OUT/$run_name" "$R/$run_name" "$LOG" "$HF_UPLOAD_REPO" "$SESSION_TAG" <<'PY'
import pathlib, sys
from huggingface_hub import HfApi

run_name, out_dir, res_dir, prog_log, repo_id, tag = sys.argv[1:]
api = HfApi()
out_dir, res_dir = pathlib.Path(out_dir), pathlib.Path(res_dir)

files = []
for p in [out_dir / "config.yaml", out_dir / "summary.json", out_dir / "labless_submission.json",
          out_dir / "eval" / "aggregate.json", res_dir / "train.log", res_dir / "eval.log",
          res_dir / "submit.log", pathlib.Path(prog_log)]:
    if p.exists():
        rel = f"runs/{tag}/{run_name}/{p.name}" if p.name != "aggregate.json" else f"runs/{tag}/{run_name}/eval_aggregate.json"
        files.append((p, rel))

for p, rel in files:
    try:
        api.upload_file(path_or_fileobj=str(p), path_in_repo=rel, repo_id=repo_id, repo_type="dataset",
                        commit_message=f"{tag}/{run_name}: upload {p.name}")
    except Exception as e:
        print(f"HF upload warn ({p.name}): {e}")
print(f"HF uploaded {len(files)} files for {run_name}")
PY
) >> "$LOG" 2>&1 || true
}

# --- 3. Smoke mode: 3-min test of D4 (covers filelist + sample_weights_file + ViT-L natinit + ixi_age eval) ---
if [ "$MODE" = smoke ]; then
  phase smoke_filelist
  (cd "$N" && uv run --no-sync python -c "
import pandas as pd, pathlib
s = pd.read_parquet('$D/fomo300k/tables/shards.parquet', columns=['path','shard']).set_index('path')['shard']
have = {p.relative_to('$D/fomo300k').as_posix() for p in pathlib.Path('$D/fomo300k/shards').glob('*.zip')}
paths = [p for p in open('src/nanobrain/config/fomo300k_qc_semdedup98_subjsafe.txt').read().split() if s.get(p) in have]
open('/root/smoke_filelist.txt','w').write('\n'.join(paths) + '\n')
print('smoke filelist:', len(paths), 'images across', len(have), 'shards')
") >> "$LOG" 2>&1 || abort "smoke filelist"

  NAME=smoke-r22-d4
  RR=$R/$NAME; mkdir -p "$RR"
  CPUS=$(pick_cpus "$NCPU")
  phase "smoke_train ($CPUS)"
  (cd "$N" && taskset -c "$CPUS" uv run --no-sync python -m nanobrain.train \
    --config config_r22_d4_ss98.yaml \
    --overrides output_dir="$OUT" name="$NAME" time_limit=3 train_filelist=/root/smoke_filelist.txt natinit.path="$P") \
    > "$RR/train.log" 2>&1 || abort "smoke_train (see $RR/train.log)"
  log "smoke_train OK: $(grep -oE '(sample weights|subject cap|modality weights).*' "$RR/train.log" | tr '\n' ' | ')"

  phase smoke_eval
  (cd "$N" && uv run --no-sync python -m brainmarks_smri vit_mae_3d ixi_age \
    --overrides "imports=[nanobrain.model]" model_kwargs.checkpoint="$OUT/$NAME/checkpoint-last.pth" \
    output_dir="$OUT/$NAME" name=eval) > "$RR/eval.log" 2>&1 || abort "smoke_eval (see $RR/eval.log)"
  log "smoke_eval OK: $(tail -5 "$RR/eval.log" | tr '\n' ' ')"

  upload_run_to_hf "$NAME"
  phase smoke_passed_ready
  push_now "SMOKE PASSED (READY FOR FULL)" "Verified SemDeDup 0.98 filelist + D4 sample_weights_file + ViT-L natinit + ixi_age eval"
  log "SMOKE PASSED! Start full session or stop pod when ready."
  exit 0
fi

# --- 4. Full unattended runs: train -> 11-task open eval -> Labless submit -> HF upload ---
IFS=';' read -ra RUNLIST <<< "$RUNS"
for spec in "${RUNLIST[@]}"; do
  NAME=${spec%%:*}
  CFG=${spec#*:}
  RR=$R/$NAME; mkdir -p "$RR"
  CPUS=$(pick_cpus "$NCPU")

  phase "train $NAME"
  T1=$(date +%s)
  (cd "$N" && taskset -c "$CPUS" uv run --no-sync python -m nanobrain.train \
    --config "$CFG" --overrides output_dir="$OUT" name="$NAME" natinit.path="$P") \
    > "$RR/train.log" 2>&1 || abort "train $NAME"
  log "train $NAME done in $(( $(date +%s)-T1 ))s (cpus=$CPUS)"
  cp "$OUT/$NAME"/*.json "$OUT/$NAME/config.yaml" "$RR/" 2>/dev/null || true

  phase "eval $NAME"
  T2=$(date +%s)
  (cd "$N" && uv run --no-sync python -m brainmarks_smri vit_mae_3d open \
    --overrides "imports=[nanobrain.model]" model_kwargs.checkpoint="$OUT/$NAME/checkpoint-last.pth" \
    output_dir="$OUT/$NAME" name=eval) > "$RR/eval.log" 2>&1 || abort "eval $NAME"
  log "eval $NAME done in $(( $(date +%s)-T2 ))s"

  if [ "$SUBMIT" = 1 ]; then
    phase "submit $NAME"
    (cd "$N" && uv run --no-sync python scripts/submit.py "$OUT/$NAME") > "$RR/submit.log" 2>&1 \
      && log "submitted $NAME: $(grep -oE 'https://labless[^ ]*' "$RR/submit.log" | tail -1)" \
      || issue "submit failed for $NAME (see $RR/submit.log)"
  fi

  upload_run_to_hf "$NAME"
  push_now "RUNNING" "Completed $NAME — uploaded logs & eval to HF"
done

phase done
push_now "DONE" "All runs complete and uploaded to HF — auto-stopping pod"
log "ALL DONE total $(( $(date +%s)-T0 ))s; holding ${HOLD_MIN}m before auto-stop (touch $W/cancel_stop to keep up)"
for i in $(seq $((HOLD_MIN * 6))); do
  [ -f "$W/cancel_stop" ] && { log "stop cancelled"; rm -f "$W/cancel_stop"; exit 0; }
  sleep 10
done
stop_pod "all runs done"
