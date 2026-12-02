#!/usr/bin/env bash
# Runs ON the SF10 node (copy to /root/guard_k.sh <step> <floor>). Each time a step-100 attempt
# ends with an error AND the kernel OOM-killed a process during that attempt, lower
# DATA_SYS_STEP100_WORKERS to max(<floor>, k - <step>) (k = the failed attempt's shard count)
# during the supervisor's 300 s pause, so the resume uses fewer shards. Failures without an
# OOM kill and planned restarts (restart_at_boundary.sh touches /root/planned_restart) leave
# the profile alone. Keeps watching until the pipeline finishes. Log: /root/guard_k.log
set -u
STEP=${1:?step}
FLOOR=${2:?floor}
S=/tmp/hollywood-runs/sf10
P=/tmp/hollywood-sf10/tools/scaleout/profiles/sf10.env
L=/root/guard_k.log
log() { echo "$(date '+%F %T') $*" >> "$L"; }
ooms() { awk '/^oom_kill /{print $2}' /proc/vmstat; }   # monotonic, unlike the dmesg ring buffer
seen=$(grep -c "ended with exit" "$S/supervisor.log")
oom_seen=$(ooms)   # OOM kills before the current attempt started
resumed=$(grep -c "supervisor: resuming" "$S/supervisor.log")
log "watching (on OOM: k - $STEP, floor $FLOOR; failures so far: $seen, OOM kills so far: $oom_seen)"
while true; do
  grep -q "finished successfully" "$S/supervisor.log" && { log "pipeline finished; exiting"; exit 0; }
  r=$(grep -c "supervisor: resuming" "$S/supervisor.log")
  [ "$r" -gt "$resumed" ] && { resumed=$r; oom_seen=$(ooms); }
  now=$(grep -c "ended with exit" "$S/supervisor.log")
  if [ "$now" -gt "$seen" ]; then
    seen=$now
    oom_now=$(ooms)
    k=$(grep -oE "\[Parallel\] step 100 with [0-9]+ workers" "$S/run.log" | tail -1 | grep -oE "with [0-9]+" | grep -oE "[0-9]+")
    step=$(grep -E "^STEP" "$S/run.log" | tail -1)
    log "failure seen: $(grep "ended with exit" "$S/supervisor.log" | tail -1); last attempt k=$k; $step; new OOM kills: $((oom_now - oom_seen))"
    if [ -n "$(find /root/planned_restart -mmin -15 2>/dev/null)" ]; then
      log "planned restart (restart_at_boundary.sh); ignored"
      rm -f /root/planned_restart
    elif [ "$oom_now" -gt "$oom_seen" ] && [ -n "$k" ] && echo "$step" | grep -q "STEP 100"; then
      new=$((k - STEP)); [ "$new" -lt "$FLOOR" ] && new=$FLOOR
      if [ "$new" -lt "$k" ]; then
        cp "$P" "/root/sf10.env.pre_guard_k.$(date +%H%M%S)"
        sed -i "s/^DATA_SYS_STEP100_WORKERS=[0-9]*\$/DATA_SYS_STEP100_WORKERS=$new/" "$P"
        log "fell back: $(grep -E '^DATA_SYS_STEP100_WORKERS=' "$P")"
      else
        log "already at the floor ($k); profile unchanged"
      fi
    else
      log "no OOM kill or not in step 100; profile unchanged"
    fi
    oom_seen=$oom_now
  fi
  sleep 20
done
