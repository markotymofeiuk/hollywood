#!/usr/bin/env bash
# Offline SF10 dress rehearsal with the fake LLM (no API quota).
#
#   systemd-run --scope -p MemoryMax=70G -p MemorySwapMax=0 nice -n 5 \
#       tools/scaleout/sf10_rehearsal.sh <workspace> [n_titles]
#
# Entity steps 10-60 run one by one in research mode; a step that fails there
# is recorded in status.log and re-run in debug mode (fallbacks allowed), so
# one capacity failure does not hide the next. Steps 70-98 and then step 100
# run in debug mode. Per-step RSS goes to monitor_*.csv. Step 100 runs until
# it is stopped. n_titles defaults to 2,300,000 (below the title grammar's
# ~2.37M limit) so the run gets past step 60.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
W="${1:?workspace}"
N_TITLES="${2:-2300000}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
PY="$REPO/.venv/bin/python"
P="$W.env"

rm -rf "$W" && "$REPO/tools/scaleout/make_workspace.sh" "$W" > /dev/null
for f in "$REPO"/tools/scaleout/artifacts/large/*.json; do cp "$f" "$W/"; done
sed -e "s/^RUN_PROFILE=.*/RUN_PROFILE=$(basename "$W")/" -e "s/^N_TITLES=.*/N_TITLES=$N_TITLES/" \
    "$REPO/tools/scaleout/profiles/sf10.env" > "$P"
cd "$W"
export LLM_PROVIDER=fake DATA_SYS_LLM_RPM=0 DATA_SYS_LLM_TPM=0 DATA_SYS_LLM_CONCURRENCY=16
export DATA_SYS_LLM_MAX_ATTEMPTS=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 DATA_SYS_NEAR_DUPLICATE_LIMIT=0
export DATA_SYS_FAST_POOL_SAMPLING=1

log() { echo "$(date '+%F %T') $*" >> "$W/status.log"; }
run() {  # run <tag> <run_pipeline args...>
  local tag="$1"; shift
  echo "=== $tag $(date '+%F %T')" >> "$W/run.log"
  "$PY" "$REPO/tools/scaleout/monitor.py" --out "$W/monitor_$tag" --interval 10 -- \
    "$PY" run_pipeline.py --profile-file "$P" "$@" >> "$W/run.log" 2>&1
}

log "start (repo $(git -C "$REPO" log --oneline -1), n_titles $N_TITLES)"
for s in 10 20 30 40 50 60; do
  run "s${s}_research" --mode research --only "$s"; rc=$?
  log "step $s research exit $rc"
  if [ "$rc" -ne 0 ]; then
    run "s${s}_debug" --mode debug --only "$s" --force; rc=$?
    log "step $s debug exit $rc"
    [ "$rc" -ne 0 ] && { log "stop: step $s failed in debug mode too"; exit 1; }
  fi
done
run s70_98 --mode debug --from-step 70 --until-step 98; rc=$?
log "steps 70-98 debug exit $rc"
[ "$rc" -ne 0 ] && { log "stop: steps 70-98 failed"; exit 1; }
run s100 --mode debug --only 100 --force --reset-step100-resume; rc=$?
log "step 100 debug exit $rc"
