#!/usr/bin/env bash
# Runs ON the SF10 node (copy to /root/guard_k.sh <safe_k>). If a step-100 attempt that ran
# with more than <safe_k> shards ends with an error while in step 100, set
# DATA_SYS_STEP100_WORKERS=<safe_k> during the supervisor's 300 s pause so the resume uses
# the setup that is known to fit. Ignores attempts with <= safe_k shards (e.g. planned
# restarts). Planned restarts (restart_at_boundary.sh touches /root/planned_restart) are
# ignored. Acts once, then exits. Log: /root/guard_k.log
set -u
SAFE=${1:?safe k}
S=/tmp/hollywood-runs/sf10
P=/tmp/hollywood-sf10/tools/scaleout/profiles/sf10.env
L=/root/guard_k.log
log() { echo "$(date '+%F %T') $*" >> "$L"; }
seen=$(grep -c "ended with exit" "$S/supervisor.log")
log "watching (safe k=$SAFE, failures so far: $seen)"
while true; do
  grep -q "finished successfully" "$S/supervisor.log" && { log "pipeline finished; exiting"; exit 0; }
  now=$(grep -c "ended with exit" "$S/supervisor.log")
  if [ "$now" -gt "$seen" ]; then
    seen=$now
    k=$(grep -oE "\[Parallel\] step 100 with [0-9]+ workers" "$S/run.log" | tail -1 | grep -oE "with [0-9]+" | grep -oE "[0-9]+")
    step=$(grep -E "^STEP" "$S/run.log" | tail -1)
    log "failure seen: $(grep "ended with exit" "$S/supervisor.log" | tail -1); last attempt k=$k; $step"
    if [ -n "$(find /root/planned_restart -mmin -15 2>/dev/null)" ]; then
      log "planned restart (restart_at_boundary.sh); ignored"
      rm -f /root/planned_restart
      continue
    fi
    if [ -n "$k" ] && [ "$k" -gt "$SAFE" ] && echo "$step" | grep -q "STEP 100"; then
      cp "$P" /root/sf10.env.pre_guard_k
      sed -i "s/^DATA_SYS_STEP100_WORKERS=[0-9]*\$/DATA_SYS_STEP100_WORKERS=$SAFE/" "$P"
      log "fell back: $(grep -E '^DATA_SYS_STEP100_WORKERS=' "$P") (OOM kills so far: $(dmesg | grep -c 'Out of memory: Killed'))"
      exit 0
    fi
  fi
  sleep 20
done
