#!/usr/bin/env bash
# Runs ON the SF10 node (copy to /root/restart_at_boundary.sh). Restart step 100 at the next
# year checkpoint so that profile/code changes made beforehand take effect: wait for a new
# "saved after year" line and for the async commit writer (commit.lock), then TERM the
# step-100 parent and its shards; the supervisor resumes 300 s later from that year.
# Log: /root/restart_at_boundary.log
set -u
S=/tmp/hollywood-runs/sf10
L=/root/restart_at_boundary.log
log() { echo "$(date '+%F %T') $*" >> "$L"; }
sup_lines=$(wc -l < "$S/supervisor.log")
pipeline_ended() { tail -n +$((sup_lines + 1)) "$S/supervisor.log" | grep -qE "ended with exit|finished successfully|giving up|STOP"; }
n0=$(grep -c "saved after year" "$S/run.log")
log "waiting for the next year checkpoint (now $n0; last: $(grep "saved after year" "$S/run.log" | tail -1 | sed 's/^ *//'))"
until [ "$(grep -c "saved after year" "$S/run.log")" -gt "$n0" ]; do
  pipeline_ended && { log "pipeline ended meanwhile; the resume picks the changes up; done"; exit 0; }
  sleep 15
done
log "checkpoint: $(grep "saved after year" "$S/run.log" | tail -1 | sed 's/^ *//')"
lock="$S/_step100_resume/commit.lock"
for _ in $(seq 1 240); do
  [ -f "$lock" ] && flock -n "$lock" true && break
  sleep 5
done
flock -n "$lock" true || { log "commit writer still busy after 20 min; not stopping"; exit 1; }
gm=""
for p in $(pgrep -f "[g]enerate_movies.py --base_dir $S"); do
  pp=$(ps -o ppid= -p "$p" | tr -d ' ')
  tr '\0' ' ' < "/proc/$pp/cmdline" 2>/dev/null | grep -q "generate_movies.py" || gm="$gm $p"
done
gm=$(echo $gm)
case "$gm" in ""|*" "*) log "step-100 parent not unique: [$gm]; not stopping"; exit 1 ;; esac
kids=$(pgrep -P "$gm" | tr '\n' ' ')
log "commit done; stopping step 100 (pid $gm, shards: $kids)"
touch /root/planned_restart  # guard_k.sh ignores this failure
kill -TERM $kids "$gm"
until pipeline_ended; do sleep 10; done
log "supervisor: $(tail -n 1 "$S/supervisor.log")"
