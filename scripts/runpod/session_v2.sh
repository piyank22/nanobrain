#!/bin/bash
# Single-H100 two-phase session:
#   STEP=A: setup -> download FOMO300K + Open Eval ONCE -> extract ViT-L/8 1024-d embeddings
#           -> run audit_and_build_v2.py --mode audit -> upload embeddings & audit_report.txt to HF
#           -> hold up to PAUSE_MIN (default 45m) waiting for Step B (auto-stops if unattended!).
#   STEP=B EPS=0.975: cancels Step A's idle stop -> builds /workspace/v2_curate/{fomo300k_ss_v2.txt,fomo300k_t1lock_h25_v2.tsv}
#           -> runs Option 1 (r35-t1hier25-modpair-v2-s213) + Option 2A (r22-ss-modpair-v2-s213)
#           -> auto-submits both to Labless (dirty: false) -> uploads all artifacts to HF -> auto-stops pod!
set -uo pipefail
ulimit -n 65536 2>/dev/null || true

STEP=${STEP:-A}
EPS=${EPS:-0.988}
SUBMIT=${SUBMIT:-1}
NCPU=${NCPU:-16}
RATE=${RATE:-4.39}
HARDSTOP_HOURS=${HARDSTOP_HOURS:-5}
PAUSE_MIN=${PAUSE_MIN:-45}
HOLD_MIN=${HOLD_MIN:-2}
FAIL_HOLD_MIN=${FAIL_HOLD_MIN:-0}
W=${W:-/workspace}
D=${D:-/root/data}
P=${P:-/root/pretrained/facebook_vit-mae-large}
V2=${V2:-$W/v2_curate}
N=$(cd "$(dirname "$0")/../.." && pwd)
HF_UPLOAD_REPO=${HF_UPLOAD_REPO:-piyank22/nanobrain-curation-cache}
UPLOAD_TOK=${HF_WRITE_TOKEN:-${HF_TOKEN:-}}
CKPT_LOCAL=${CKPT_LOCAL:-$W/output/r22-hier25-ss98-s213/checkpoint-last.pth}
CKPT_HF_PATH=${CKPT_HF_PATH:-checkpoints/r22_hier25_model_fp16.pt}
SESSION_TAG=${SESSION_TAG:-r22_v2_$(date -u +%Y%m%d)}
RUNS=${RUNS:-r22-ss-mp-v2-s213:config_r22_ss_modpair_v2.yaml;r35-t1h-mp-v2-s213:config_r35_t1hier25_modpair_v2.yaml}
EVAL_CONCAT=${EVAL_CONCAT:-1}
CONCAT_NAME=${CONCAT_NAME:-concat-r22-r35-s213}
PREBUILT_V2=${PREBUILT_V2:-0}
RUN_SMOKE=${RUN_SMOKE:-1}
TERMINATE=${TERMINATE:-1}
UPLOAD_CKPTS=${UPLOAD_CKPTS:-1}

OUT=$W/output
R=$W/results
LOG=$W/progress.log
mkdir -p "$OUT" "$R" "$D" "$V2" /root/.cache/nanobrain

export UV_CACHE_DIR=/root/.cache/uv HF_HOME=/root/.cache/huggingface PIP_CACHE_DIR=/root/.cache/pip
export BRAINMARKS_SMRI_DATA=$D HF_XET_HIGH_PERFORMANCE=1 PATH=/root/.local/bin:$PATH
export W D OUT R LOG HF_UPLOAD_REPO TERMINATE

log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
phase(){ echo "$1" > "$W/phase"; log "PHASE $1"; }
issue(){ log "ISSUE: $*"; echo "$(date -u +%FT%TZ) $*" >> "$W/issues.log"; }
push_now(){ PUSH_ONCE=1 PUSH_BADGE="$1" PUSH_NOTE="${2:-}" bash "$N/scripts/runpod/train_ticker.sh" "$T0" "$RATE"; }
stop_pod(){ log "CLEANING UP POD (TERMINATE=$TERMINATE): $1"; sync; TERMINATE="$TERMINATE" FAIL_HOLD_MIN="$FAIL_HOLD_MIN" bash "$N/scripts/runpod/stop.sh" "$1"; }
upload_abort_logs_to_hf(){
  [ -n "$HF_UPLOAD_REPO" ] && [ -n "$UPLOAD_TOK" ] || return 0
  (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python - "$R" "$LOG" "$W/issues.log" "$HF_UPLOAD_REPO" "$SESSION_TAG" <<'PY'
import pathlib, sys
from huggingface_hub import HfApi
res_dir, prog_log, iss_log, repo_id, tag = sys.argv[1:]
api = HfApi()
files = []
for p in [pathlib.Path(prog_log), pathlib.Path(iss_log)]:
    if p.exists(): files.append((p, f"runs/{tag}/abort_logs/{p.name}"))
for p in sorted(pathlib.Path(res_dir).rglob("*.log")):
    rel = str(p.relative_to(res_dir)).replace("/", "__")
    files.append((p, f"runs/{tag}/abort_logs/{rel}"))
for p, rel in files[-12:]:
    try:
        api.upload_file(path_or_fileobj=str(p), path_in_repo=rel, repo_id=repo_id, repo_type="dataset",
                        commit_message=f"{tag}: abort log {p.name}")
    except Exception:
        pass
PY
  ) >/dev/null 2>&1 || true
}
abort(){
  issue "$1"
  phase "FAILED: $1"
  upload_abort_logs_to_hf
  push_now "FAILED" "$1"
  stop_pod "failed: $1"
  exit 1
}

T0=$(date +%s)

# Armed hardstop backstop (auto-terminates pod so neither GPU nor disk keeps billing)
cat > /root/hardstop.sh <<'HS'
#!/bin/bash
TARGET=$1
SCRIPT_STOP=$2
while [ "$(date +%s)" -lt "$TARGET" ]; do sleep 30; done
TERMINATE=1 FAIL_HOLD_MIN=0 bash "$SCRIPT_STOP" "hardstop timer reached"
HS
chmod +x /root/hardstop.sh
HARDSTOP_EPOCH=$(( T0 + HARDSTOP_HOURS * 3600 ))
if ! ps -ef | grep -q '[h]ardstop.sh'; then
  nohup bash /root/hardstop.sh "$HARDSTOP_EPOCH" "$N/scripts/runpod/stop.sh" >/dev/null 2>&1 &
  log "armed /root/hardstop.sh at +${HARDSTOP_HOURS}h (TERMINATE=1)"
fi
if ! ps -ef | grep -q '[t]rain_ticker.sh'; then
  nohup bash "$N/scripts/runpod/train_ticker.sh" "$T0" "$RATE" >/dev/null 2>&1 &
fi

# Hydrate Labless token from env
if [ -n "${LABLESS_TOKEN:-}" ] && [ ! -f /root/.cache/nanobrain/labless_token.json ]; then
  python3 -c 'import json, os, pathlib; p = pathlib.Path("/root/.cache/nanobrain/labless_token.json"); p.write_text(json.dumps({"access_token": os.environ["LABLESS_TOKEN"]})); p.chmod(0o600)'
  log "hydrated Labless token from environment"
fi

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

timed_dl(){
  local name=$1; shift
  local inc=(); for pat in "$@"; do inc+=(--include "$pat"); done
  local b0=$(du -sb "$D" | cut -f1) t0=$(date +%s)
  (cd "$N" && uv run --no-sync hf download medarc/brainmarks-smri --repo-type dataset --local-dir "$D" "${inc[@]}") \
    >> "$R/download_${name}.log" 2>&1 || return 1
  local b1=$(du -sb "$D" | cut -f1) s=$(( $(date +%s)-t0 )); [ "$s" -lt 1 ] && s=1
  log "download $name bytes=$((b1-b0)) seconds=$s MBps=$(( (b1-b0)/s/1000000 ))"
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

# --- Common setup (fast no-op when already done) ---
phase setup
command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh) >> "$R/setup.log" 2>&1 || abort "setup: uv"
(cd "$N" && uv sync) >> "$R/setup.log" 2>&1 || abort "setup: uv sync"
(cd "$N" && git checkout -- uv.lock 2>/dev/null || true)
echo "BRAINMARKS_SMRI_DATA=$D" > "$N/.env"
if [ ! -f "$P/model.safetensors" ]; then
  (cd "$N" && uv run --no-sync hf download facebook/vit-mae-large pytorch_model.bin config.json --local-dir "$P" \
    && uv run --no-sync python -c "import torch; from safetensors.torch import save_file; sd = torch.load('$P/pytorch_model.bin', map_location='cpu', weights_only=True); save_file({k: v.contiguous() for k, v in sd.items()}, '$P/model.safetensors')") \
    >> "$R/setup.log" 2>&1 || abort "setup: vit-mae-large"
fi
log "setup OK (STEP=$STEP code=$(cd "$N" && git rev-parse --short HEAD) dirty=$(cd "$N" && git status --porcelain | wc -l))"

# ==================== STEP A: Download + Extract ViT-L/8 + Audit + Pause ====================
if [ "$STEP" = "A" ]; then
  rm -f "$W/start_step_b"
  if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
    phase download
    timed_dl tables "fomo300k/tables/*" || abort "download: tables"
    timed_dl shards_all "fomo300k/shards/*" || abort "download: shards_all"
    timed_dl eval_all "abide1/*" "adhd200/*" "brats2021/*" "cnp/*" "ixi/*" "openbhb/*" "soop/*" "ucsf_pdgm/*" "upenn_gbm/*" || abort "download: eval_all"
  else
    log "SKIP_DOWNLOAD=1: reusing existing $D"
  fi

  # Locate or download rescued ViT-L/8 checkpoint
  CKPT_USE="$CKPT_LOCAL"
  if [ ! -f "$CKPT_USE" ]; then
    CKPT_USE="$V2/r22_hier25_model_fp16.pt"
    if [ ! -f "$CKPT_USE" ]; then
      phase download_ckpt
      (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync hf download "$HF_UPLOAD_REPO" "$CKPT_HF_PATH" --repo-type dataset --local-dir "$V2/hf_ckpt") \
        >> "$R/extract.log" 2>&1 || abort "download rescued checkpoint $CKPT_HF_PATH"
      mv "$V2/hf_ckpt/$CKPT_HF_PATH" "$CKPT_USE"
    fi
  fi
  log "Using ViT-L/8 embedder checkpoint: $CKPT_USE"

  phase extract_vitl
  QC_LIST="$V2/fomo300k_images_qc.txt"
  if [ ! -f "$QC_LIST" ]; then
    (cd "$N" && uv run --no-sync python -m nanobrain.select_images --qc-only "$QC_LIST") \
      >> "$R/extract.log" 2>&1 || abort "select_images --qc-only"
  fi
  SKIP_EVAL_FLAG=""
  if [ -f "$V2/eval_vitl_embeddings.npy" ] && [ -f "$V2/eval_vitl_meta.parquet" ]; then
    SKIP_EVAL_FLAG="--skip-eval"
    log "Reusing existing eval embeddings in $V2"
  fi
  (cd "$N" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-sync python scripts/curate/extract_vitl_embeddings.py \
    --ckpt "$CKPT_USE" --data-root "$D" --filelist "$QC_LIST" --out-dir "$V2" \
    --num-workers 16 --batch-size 32 $SKIP_EVAL_FLAG) \
    >> "$R/extract.log" 2>&1 || abort "extract_vitl_embeddings"
  log "extract_vitl done"

  phase audit_v2
  (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python scripts/curate/audit_and_build_v2.py \
    --mode audit --work-dir "$V2" --hf-repo "$HF_UPLOAD_REPO" --hf-prefix "v2_vitl_curate") \
    >> "$R/audit.log" 2>&1 || abort "audit_v2"

  phase "STEP_A_READY (glance & launch STEP=B)"
  push_now "STEP A READY — REVIEW AUDIT" "ViT-L/8 embeddings + audit_report.txt uploaded to HF; holding ${PAUSE_MIN}m for Step B"
  log "STEP A DONE! Waiting up to ${PAUSE_MIN}m for STEP=B (touch $W/start_step_b to cancel idle stop)"
  for i in $(seq $((PAUSE_MIN * 6))); do
    [ -f "$W/start_step_b" ] && { log "Step B handoff received — exiting Step A hold cleanly"; exit 0; }
    sleep 10
  done
  stop_pod "Step A pause timeout (${PAUSE_MIN}m) — no Step B triggered"
  exit 0
fi

# ==================== STEP B: Build/Fetch v2 + Train Run 1 & Run 2 + Eval 3 (Concat) ====================
if [ "$STEP" = "B" ]; then
  touch "$W/start_step_b"

  # Fresh pod support: download FOMO300K + Open Eval if not already on /root/data
  if [ ! -f "$D/fomo300k/tables/images.parquet" ] || [ ! -d "$D/fomo300k/shards" ] || [ ! -d "$D/cnp" ]; then
    phase download
    timed_dl tables "fomo300k/tables/*" || abort "download: tables"
    timed_dl shards_all "fomo300k/shards/*" || abort "download: shards_all"
    timed_dl eval_all "abide1/*" "adhd200/*" "brats2021/*" "cnp/*" "ixi/*" "openbhb/*" "soop/*" "ucsf_pdgm/*" "upenn_gbm/*" || abort "download: eval_all"
  else
    log "Reusing existing dataset in $D"
  fi

  if [ "$PREBUILT_V2" = "1" ]; then
    phase "fetch_prebuilt_v2"
    (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync hf download "$HF_UPLOAD_REPO" \
      "v2_vitl_curate/fomo300k_ss_v2.txt" "v2_vitl_curate/fomo300k_t1lock_h25_v2.tsv" \
      --repo-type dataset --local-dir "$V2/hf_v2") >> "$R/build_v2.log" 2>&1 || abort "fetch prebuilt v2 lists"
    cp "$V2/hf_v2/v2_vitl_curate/fomo300k_ss_v2.txt" "$V2/fomo300k_ss_v2.txt"
    cp "$V2/hf_v2/v2_vitl_curate/fomo300k_t1lock_h25_v2.tsv" "$V2/fomo300k_t1lock_h25_v2.tsv"
    log "fetch_prebuilt_v2 OK: $(wc -l < "$V2/fomo300k_ss_v2.txt") scans"
  else
    phase "build_v2 (eps=$EPS)"
    (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python scripts/curate/audit_and_build_v2.py \
      --mode build --work-dir "$V2" --eps "$EPS" --hf-repo "$HF_UPLOAD_REPO" --hf-prefix "v2_vitl_curate") \
      >> "$R/build_v2.log" 2>&1 || abort "build_v2 (eps=$EPS)"
    log "build_v2 OK: $(tail -n 3 "$R/build_v2.log" | tr '\n' ' | ')"
  fi

  IFS=';' read -ra RUNLIST <<< "$RUNS"

  # --- Pre-flight 7-point smoke test (RUN_SMOKE=1, ~4 min) before committing 3h GPU ---
  if [ "$RUN_SMOKE" = "1" ]; then
    phase "smoke_preflight"
    # 1. Clean git + <=20-char Labless name check + ulimit + pretrained + all 9 eval dirs
    DIRTY_N=$(cd "$N" && git status --porcelain | wc -l)
    [ "$DIRTY_N" -eq 0 ] || abort "smoke: git repo is dirty ($DIRTY_N files)"
    for spec in "${RUNLIST[@]}"; do
      RNAME=${spec%%:*}
      [ "${#RNAME}" -le 20 ] || abort "smoke: run name '$RNAME' exceeds Labless 20-char limit (${#RNAME})"
    done
    [ -f "$P/model.safetensors" ] || abort "smoke: missing pretrained $P/model.safetensors"
    for ed in abide1 adhd200 brats2021 cnp ixi openbhb soop ucsf_pdgm upenn_gbm; do
      [ -d "$D/$ed" ] || abort "smoke: missing eval dataset dir $D/$ed"
    done

    # 2. Live non-blocking Labless auth + HF write check + filelist/weights integrity (using real load_sample_weights!)
    (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python - "$SUBMIT" "$HF_UPLOAD_REPO" "$D" "$V2" <<'PY'
import json, pathlib, sys, urllib.request
import numpy as np, pandas as pd
from huggingface_hub import HfApi
from nanobrain.data import load_sample_weights

submit_on, hf_repo, d_root, v2_dir = sys.argv[1:]
# Labless live auth check (non-blocking)
if submit_on == "1":
    tp = pathlib.Path("/root/.cache/nanobrain/labless_token.json")
    assert tp.exists(), "Missing /root/.cache/nanobrain/labless_token.json"
    tok = json.loads(tp.read_text())["access_token"]
    req = urllib.request.Request(
        "https://api.labless.dev/api/auth/github/me",
        headers={"Accept": "application/json", "Authorization": f"Bearer {tok}", "User-Agent": "nanobrain-smoke/0.1"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        me = json.loads(resp.read())
    assert me.get("login"), f"Labless auth returned no login: {me}"
    print(f"smoke Labless auth OK: {me['login']}")

# HF repo access check
api = HfApi()
who = api.whoami()
info = api.dataset_info(hf_repo)
print(f"smoke HF auth OK: user={who.get('name')} repo={info.id}")

# Filelist & weights integrity against shards.parquet via real production loader
shards = set(pd.read_parquet(pathlib.Path(d_root) / "fomo300k/tables/shards.parquet", columns=["path"])["path"].tolist())
ss_paths = (pathlib.Path(v2_dir) / "fomo300k_ss_v2.txt").read_text().split()
assert len(ss_paths) > 100000, f"Unexpected ss_v2 count: {len(ss_paths)}"
missing = [p for p in ss_paths if p not in shards]
assert not missing, f"{len(missing)} paths missing from shards.parquet (e.g. {missing[:3]})"
wt = load_sample_weights(ss_paths, pathlib.Path(v2_dir) / "fomo300k_t1lock_h25_v2.tsv").numpy()
assert len(wt) == len(ss_paths), f"Weight rows {len(wt)} != filelist {len(ss_paths)}"
assert np.isfinite(wt).all() and (wt > 0).all(), "Invalid/non-positive weights"
print(f"smoke filelist & weights OK: {len(ss_paths):,} scans, 0 missing, w=[{wt.min():.3f}, {wt.max():.3f}]")
PY
    ) >> "$LOG" 2>&1 || abort "smoke: auth or filelist/weights integrity check failed"

    # 3. Mini training smoke on BOTH configs (Run 1 + Run 2) with real filelists & weights (2.2m each incl ~70s compile)
    CPUS_SM=$(pick_cpus "$NCPU")
    SM_CKPTS=()
    SM_IDX=0
    for spec in "${RUNLIST[@]}"; do
      SM_IDX=$((SM_IDX + 1))
      SM_CFG=${spec#*:}
      SM_NAME="_smoke_r${SM_IDX}"
      SM_RR=$R/$SM_NAME; mkdir -p "$SM_RR"
      phase "smoke_train_${SM_IDX} ($SM_CFG)"
      (cd "$N" && taskset -c "$CPUS_SM" uv run --no-sync python -m nanobrain.train \
        --config "$SM_CFG" --overrides output_dir="$OUT" name="$SM_NAME" time_limit=2.2 natinit.path="$P") \
        > "$SM_RR/train.log" 2>&1 || abort "smoke_train_${SM_IDX} failed (see $SM_RR/train.log)"
      [ -f "$OUT/$SM_NAME/checkpoint-last.pth" ] || abort "smoke_train_${SM_IDX}: missing checkpoint-last.pth"
      [ -f "$OUT/$SM_NAME/summary.json" ] || abort "smoke_train_${SM_IDX}: missing summary.json"
      [ -f "$OUT/$SM_NAME/source.tar.gz" ] || abort "smoke_train_${SM_IDX}: missing source.tar.gz"
      python3 - "$OUT/$SM_NAME" "$SM_IDX" <<'PY' >> "$LOG" 2>&1 || abort "smoke_train_${SM_IDX}: summary/tar check failed"
import json, math, pathlib, sys, tarfile
run_dir, idx = pathlib.Path(sys.argv[1]), sys.argv[2]
s = json.loads((run_dir / "summary.json").read_text())
assert not s["git"]["dirty"], f"summary git.dirty={s['git']['dirty']}"
assert s["step"] >= 20, f"too few smoke steps: {s['step']}"
assert math.isfinite(s["final_loss"]), f"non-finite loss: {s['final_loss']}"
with tarfile.open(run_dir / "source.tar.gz") as t:
    assert len(t.getmembers()) > 0
print(f"smoke_train_{idx} summary OK: step={s['step']}, loss={s['final_loss']:.4f}, dirty={s['git']['dirty']}")
PY
      SM_CKPTS+=("$OUT/$SM_NAME/checkpoint-last.pth")
    done

    # 4. Mini eval smoke on ixi_age for single model (vit_mae_3d) AND 2-model concat (concat_vit_mae_3d)
    phase "smoke_eval_single"
    (cd "$N" && uv run --no-sync python -m brainmarks_smri vit_mae_3d ixi_age \
      --overrides "imports=[nanobrain.model]" model_kwargs.checkpoint="${SM_CKPTS[0]}" \
      output_dir="$OUT/_smoke_r1" name=eval) > "$R/_smoke_r1/eval.log" 2>&1 \
      || abort "smoke_eval_single failed (see $R/_smoke_r1/eval.log)"
    log "smoke_eval_single OK"

    if [ "$EVAL_CONCAT" = "1" ] && [ "${#SM_CKPTS[@]}" -ge 2 ]; then
      phase "smoke_eval_concat"
      mkdir -p "$R/_smoke_concat" "$OUT/_smoke_concat"
      (cd "$N" && PYTHONPATH="$N" uv run --no-sync python -m brainmarks_smri concat_vit_mae_3d ixi_age \
        --overrides "imports=[scripts.runpod.concat_model]" \
        model_kwargs.checkpoint1="${SM_CKPTS[0]}" model_kwargs.checkpoint2="${SM_CKPTS[1]}" \
        output_dir="$OUT/_smoke_concat" name=eval) > "$R/_smoke_concat/eval.log" 2>&1 \
        || abort "smoke_eval_concat failed (see $R/_smoke_concat/eval.log)"
      log "smoke_eval_concat OK (2048-d concat verified)"
    fi

    # 5. Clean up temporary smoke dirs & verify git is still spotless
    rm -rf "$OUT"/_smoke_* "$R"/_smoke_*
    DIRTY_N2=$(cd "$N" && git status --porcelain | wc -l)
    [ "$DIRTY_N2" -eq 0 ] || abort "smoke: git became dirty after smoke ($DIRTY_N2 files)"
    log "SMOKE_ALL_PASSED — starting full unattended Step B training!"
    push_now "RUNNING" "Pre-flight smoke PASSED (auth, filelists, both configs, single+concat eval) — starting full runs"
  fi

  DONE_RUNS=()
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
    if [ "$UPLOAD_CKPTS" = "1" ] && [ -n "$HF_UPLOAD_REPO" ] && [ -n "$UPLOAD_TOK" ] && [ -f "$OUT/$NAME/checkpoint-last.pth" ]; then
      SAFE_CKPT=$(echo "$NAME" | tr '-' '_')
      phase "upload_ckpt $NAME"
      (cd "$N" && HF_TOKEN="$UPLOAD_TOK" uv run --no-sync python scripts/runpod/rescue_ckpt.py \
        --src "$OUT/$NAME/checkpoint-last.pth" --dst "/tmp/${SAFE_CKPT}_fp16.pt" \
        --hf-repo "$HF_UPLOAD_REPO" --hf-path "checkpoints/${SAFE_CKPT}_fp16.pt") >> "$LOG" 2>&1 \
        && { rm -f "/tmp/${SAFE_CKPT}_fp16.pt"; log "uploaded fp16 ckpt checkpoints/${SAFE_CKPT}_fp16.pt"; } \
        || issue "fp16 ckpt upload failed for $NAME (see $LOG)"
    fi
    push_now "RUNNING" "Completed $NAME — uploaded logs, eval & fp16 ckpt to HF"
    DONE_RUNS+=("$NAME")
  done

  # Diagnostic Eval 3: concatenate Run 1 + Run 2 embeddings (2048-d, NOT submitted to Labless)
  if [ "$EVAL_CONCAT" = "1" ] && [ "${#DONE_RUNS[@]}" -ge 2 ]; then
    CK1="$OUT/${DONE_RUNS[0]}/checkpoint-last.pth"
    CK2="$OUT/${DONE_RUNS[1]}/checkpoint-last.pth"
    if [ -f "$CK1" ] && [ -f "$CK2" ]; then
      RR=$R/$CONCAT_NAME; mkdir -p "$RR" "$OUT/$CONCAT_NAME"
      phase "eval_concat $CONCAT_NAME"
      T3=$(date +%s)
      (cd "$N" && PYTHONPATH="$N" uv run --no-sync python -m brainmarks_smri concat_vit_mae_3d open \
        --overrides "imports=[scripts.runpod.concat_model]" \
        model_kwargs.checkpoint1="$CK1" model_kwargs.checkpoint2="$CK2" \
        output_dir="$OUT/$CONCAT_NAME" name=eval) > "$RR/eval.log" 2>&1 \
        && log "eval_concat $CONCAT_NAME done in $(( $(date +%s)-T3 ))s" \
        || issue "eval_concat failed (see $RR/eval.log)"
      upload_run_to_hf "$CONCAT_NAME"
      push_now "RUNNING" "Completed diagnostic concat eval ($CONCAT_NAME)"
    fi
  fi

  phase done
  push_now "DONE" "Step B complete — auto-terminating pod (TERMINATE=$TERMINATE)"
  log "ALL DONE total $(( $(date +%s)-T0 ))s; holding ${HOLD_MIN}m before cleanup (TERMINATE=$TERMINATE)"
  for i in $(seq $((HOLD_MIN * 6))); do
    [ -f "$W/cancel_stop" ] && { log "cleanup cancelled"; rm -f "$W/cancel_stop"; exit 0; }
    sleep 10
  done
  stop_pod "Step B all runs done"
fi
