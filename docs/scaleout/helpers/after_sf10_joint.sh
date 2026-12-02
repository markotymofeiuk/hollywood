#!/usr/bin/env bash
# Runs ON fleckenstein (copy to /root/after_sf10_joint.sh). Start M6 on SF10 as soon as the SF10
# pipeline has finished successfully (supervisor.log), in joint mode: one SQL text per query for
# SF1 and SF10 (user, 2026-12-02: "I need identical SQL at both scales"). SF1's export is in
# /tmp/hollywood-runs/sf1 and its stored candidate pools in /tmp/hollywood-runs/m6-sf1 (copied
# from ecotype). Stops without starting M6 if the run gives up or is stopped. Log: /root/after_sf10.log
set -u
S=/tmp/hollywood-runs/sf10; L=/root/after_sf10.log
start_lines=$(wc -l < $S/supervisor.log)
echo "$(date '+%F %T') [joint] waiting for SF10 to finish (supervisor.log after line $start_lines)" >> $L
while true; do
  new=$(tail -n +$((start_lines + 1)) $S/supervisor.log)
  echo "$new" | grep -q "pipeline finished successfully" && break
  if echo "$new" | grep -qE "giving up|STOP file present"; then
    echo "$(date '+%F %T') SF10 did not finish successfully; M6 not started" >> $L; exit 1
  fi
  sleep 120
done
for f in $S/imdb_schema/imdb.duckdb /tmp/hollywood-runs/sf1/imdb_schema/imdb.duckdb; do
  [ -f "$f" ] || { echo "$(date '+%F %T') missing $f; M6 not started" >> $L; exit 1; }
done
echo "$(date '+%F %T') SF10 finished; starting joint M6 (git $(git -C /tmp/hollywood-m6 log --oneline -1 | cut -c1-7))" >> $L
cd /tmp/hollywood-m6 && PY=/tmp/hollywood/.venv/bin/python bash tools/scaleout/m6_run.sh $S /tmp/hollywood-runs/m6-sf10 \
  --db hollywood_sf10 --parallel 32 --joint sf1=/tmp/hollywood-runs/sf1,hollywood_sf1 \
  --joint-pool '/tmp/hollywood-runs/m6-sf1/{wl}_[0-9]*/candidates/*/candidates.csv' >> $L 2>&1
echo "$(date '+%F %T') M6 SF10 pass finished: $(tr '\n' ' ' < /tmp/hollywood-runs/m6-sf10/final/coverage.txt 2>/dev/null)" >> $L
# Second pass for queries without a joint selection: mine SF1 with SF10 as the joint dataset
# (the SF1 search with the SF10 constraint), pools = SF10's candidates of the first pass.
missing=""
for wl in job_light job job_complex; do
  for q in $(ls queries/$wl/*.sql | xargs -n1 basename | sed 's/\.sql$//'); do
    [ -f /tmp/hollywood-runs/m6-sf10/final/$wl/$q.sql ] || missing="$missing,$wl/$q"
  done
done
missing=${missing#,}
if [ -n "$missing" ]; then
  echo "$(date '+%F %T') second pass (SF1 miner, joint SF10) for: $missing" >> $L
  PY=/tmp/hollywood/.venv/bin/python bash tools/scaleout/m6_run.sh /tmp/hollywood-runs/sf1 /tmp/hollywood-runs/m6-sf1-joint \
    --db hollywood_sf1 --parallel 32 --phases mine,collect --only "$missing" --joint sf10=$S,hollywood_sf10 \
    --joint-pool '/tmp/hollywood-runs/m6-sf10/mine/{wl}/*/candidates/*/candidates.csv' >> $L 2>&1
fi
# One workload for both scales: <m6-joint>/final/<wl>/*.sql
J=/tmp/hollywood-runs/m6-joint; rm -rf $J/final; mkdir -p $J/final
for wl in job_light job job_complex; do
  mkdir -p $J/final/$wl
  cp /tmp/hollywood-runs/m6-sf10/final/$wl/*.sql $J/final/$wl/ 2>/dev/null
  for f in /tmp/hollywood-runs/m6-sf1-joint/final/$wl/*.sql; do
    [ -f "$f" ] && [ ! -f $J/final/$wl/$(basename $f) ] && cp "$f" $J/final/$wl/
  done
  n=$(ls $J/final/$wl | wc -l); src=$(ls queries/$wl/*.sql | wc -l)
  miss=$(comm -13 <(ls $J/final/$wl | sort) <(ls queries/$wl | grep '\.sql$' | sort) | tr '\n' ' ')
  echo "$wl: $n of $src${miss:+ (missing: $miss)}" >> $J/final/coverage.txt
done
echo "$(date '+%F %T') JOINT M6 finished: $(tr '\n' ' ' < $J/final/coverage.txt)" >> $L
