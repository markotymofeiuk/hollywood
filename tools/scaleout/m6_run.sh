#!/usr/bin/env bash
# M6: choose the literals of JOB-Light (70), JOB (113) and JOB-Complex (30) for a generated
# dataset, then collect the final workloads.
#
#   m6_run.sh <dataset-dir> <out-dir> [--db NAME] [--parallel N] [--container NAME]
#             [--phases load,mine,collect] [--only wl/query,...]
#
# <dataset-dir> must be under /tmp/hollywood-runs (mounted at /runs in the container) and hold
# the pipeline export imdb_schema/*.csv and imdb_schema/imdb.duckdb. Postgres 16 runs in Docker
# with the settings used at SF0.1/SF1 (shared_buffers 1GB, work_mem 64MB, no parallel gather),
# data in /tmp/pgdata-<db>, no published port, random password that is never written out.
#
# Built-in lessons from SF1 (2026-11-29/30):
#  - one miner per query, N at a time (chunks ran their queries one after another; JOB-Complex 09
#    alone took 18 h+ and held up the rest of its chunk);
#  - DuckDB for exact counts and for the search's has-row probes (--count-engine/--exists-engine
#    duckdb): at SF1 a Postgres probe of JOB-Complex 17 took 63 s against an 8 s cap, so 17 and 19
#    mined to zero rows. The Postgres agreement check is capped at 5 s (DuckDB value on timeout);
#  - one statistics snapshot: ANALYZE once after the load, miners run with --skip-analyze
#    (each miner start used to re-sample, which changed estimates and so the selection);
#  - python -X faulthandler and one retry when a miner dies without its summary (SF1 had one
#    intermittent segfault);
#  - stage 2 (select_literals.py, rank-sum) right after each query is mined: Postgres
#    EXPLAIN ANALYZE capped at 60 s, DuckDB count when it times out (pg_actual_source=duckdb).
#
# Re-running skips queries whose selection exists (<out>/selected/<wl>/<q>/<wl>/<q>.sql).
# Progress: <out>/status.log; final workloads: <out>/final/<wl>/*.sql and <out>/final/coverage.txt.
set -uo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
DS="${1:?dataset dir}"; R="${2:?out dir}"; shift 2
DB=""; P=24; C=pg_bench; PHASES=load,mine,collect; ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --db) DB="$2"; shift ;;
    --parallel) P="$2"; shift ;;
    --container) C="$2"; shift ;;
    --phases) PHASES="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
DS="$(cd "$DS" && pwd)"; mkdir -p "$R"; R="$(cd "$R" && pwd)"
[[ "$DS" == /tmp/hollywood-runs/* ]] || { echo "dataset must be under /tmp/hollywood-runs" >&2; exit 2; }
DB="${DB:-hollywood_$(basename "$DS" | tr -c 'a-zA-Z0-9_\n' _)}"
DUCK="$DS/imdb_schema/imdb.duckdb"
PY="${PY:-$repo/.venv/bin/python}"
WORKLOADS="job_light job job_complex"
log() { echo "$(date '+%F %T') $*" | tee -a "$R/status.log"; }
psql_c() { docker exec -i "$C" psql -X -q -v ON_ERROR_STOP=1 -U postgres "$@"; }

phase_load() {
  if ! docker ps --format '{{.Names}}' | grep -qx "$C"; then
    log "starting Postgres container $C (data /tmp/pgdata-$DB)"
    docker run -d --name "$C" --shm-size 1g -e POSTGRES_PASSWORD="$(openssl rand -hex 16)" \
      -v /tmp/hollywood-runs:/runs -v "/tmp/pgdata-$DB:/var/lib/postgresql/data" postgres:16 \
      -c shared_buffers=1GB -c work_mem=64MB -c max_parallel_workers_per_gather=0 > /dev/null
    for _ in $(seq 1 60); do psql_c -c "select 1" > /dev/null 2>&1 && break; sleep 2; done
  fi
  if psql_c -Atc "select 1 from pg_database where datname = '$DB'" | grep -q 1; then
    log "database $DB exists; not reloading (drop it to reload)"
    return
  fi
  log "loading $DS/imdb_schema into $DB (ends with ANALYZE: the one statistics snapshot)"
  psql_c -c "create database $DB" > /dev/null
  local t0; t0=$(date +%s)
  (cd "$repo" && "$PY" scripts/print_postgres_load_sql.py --csv-dir "/runs/${DS#/tmp/hollywood-runs/}/imdb_schema") \
    | psql_c -d "$DB" || { log "load FAILED"; exit 1; }
  log "load done in $(( $(date +%s) - t0 )) s"
}

# Mine one query (retry once on a crash), then select its literals.
one_query() {
  local wl="$1" q="$2"
  local m="$R/mine/$wl/$q" s="$R/selected/$wl/$q" try rc
  mkdir -p "$m" "$s"
  for try in 1 2; do
    (cd "$repo" && "$PY" -X faulthandler experiments/mscn/vendor/exact_job_benchmark.py \
      --source-query-dir "queries/$wl" --dataset-dir "$DS" --db-name "$DB" --pg-container "$C" \
      --out-dir "$m" --historical-query-dir "" --skip-duckdb --persistent-pg \
      --emit-candidates --emit-pool 64 --beam-width 12 --candidate-limit 16 \
      --duckdb-agree "$DUCK" --count-engine duckdb --exists-engine duckdb --pg-agree-timeout-ms 5000 \
      --skip-analyze --duckdb-threads 2 --duckdb-memory-limit 2GB --query-ids "$q") \
      > "$m/mine.log" 2>&1 < /dev/null
    rc=$?
    grep -q '"dataset_id"' "$m/mine.log" && break
    log "$wl/$q: miner exit $rc without summary (try $try)"; cp "$m/mine.log" "$m/mine.try$try.log"
  done
  local cand; cand=$(ls "$m"/candidates/*/candidates.csv 2>/dev/null | head -1)
  if [[ -z "$cand" ]] || [[ $(wc -l < "$cand") -le 1 ]]; then
    log "$wl/$q: NO CANDIDATES ($(grep -o "finished $q: [^,]*" "$m/mine.log" | head -1))"
    return
  fi
  (cd "$repo" && "$PY" tools/scaleout/select_literals.py --candidates "$cand" --workload "$wl" --duckdb "$DUCK" \
    --pg-db "$DB" --pg-container "$C" --out-dir "$s" --timeout-sec 60 --pg-timeout-fallback \
    --duckdb-threads 2 --duckdb-memory-limit 1GB) > "$s/select.log" 2>&1 < /dev/null
  if [[ -f "$s/$wl/$q.sql" ]]; then log "$wl/$q: selected"; else log "$wl/$q: SELECTION FAILED (see $s/select.log)"; fi
}

phase_mine() {
  local todo=() wl q
  for wl in $WORKLOADS; do
    for q in $(ls "$repo/queries/$wl"/*.sql | xargs -n1 basename | sed 's/\.sql$//'); do
      [[ -n "$ONLY" && ",$ONLY," != *",$wl/$q,"* ]] && continue
      [[ -f "$R/selected/$wl/$q/$wl/$q.sql" ]] && continue
      todo+=("$wl/$q")
    done
  done
  log "mining ${#todo[@]} queries, $P at a time (code $(git -C "$repo" log --oneline -1 | cut -c1-7))"
  local item
  for item in "${todo[@]}"; do
    while [[ $(jobs -rp | wc -l) -ge $P ]]; do wait -n; done
    one_query "${item%/*}" "${item#*/}" &
  done
  wait
  log "mining finished"
}

phase_collect() {
  local wl n src missing
  rm -rf "$R/final"; mkdir -p "$R/final"
  for wl in $WORKLOADS; do
    mkdir -p "$R/final/$wl"
    cp "$R"/selected/"$wl"/*/"$wl"/*.sql "$R/final/$wl/" 2>/dev/null
    n=$(ls "$R/final/$wl" | wc -l); src=$(ls "$repo/queries/$wl"/*.sql | wc -l)
    missing=$(comm -13 <(ls "$R/final/$wl" | sort) <(ls "$repo/queries/$wl" | grep '\.sql$' | sort) | tr '\n' ' ')
    echo "$wl: $n of $src${missing:+ (missing: $missing)}" | tee -a "$R/final/coverage.txt"
  done
  log "collected: $(tr '\n' ';' < "$R/final/coverage.txt")"
}

for ph in ${PHASES//,/ }; do "phase_$ph"; done
