#!/usr/bin/env python3
"""Stage 2 of literal rebinding: pick, per query, the mined candidate that
stresses both PostgreSQL and DuckDB.

    select_literals.py --candidates <miner out>/candidates/<dataset>/candidates.csv \
        --workload job --duckdb <imdb.duckdb> --pg-db <database> --out-dir <dir>

Stage 1 (experiments/mscn/vendor/exact_job_benchmark.py --emit-candidates)
writes every nonempty final-beam literal state per query with its exact count.
The paper (Sec. 2) keeps candidates that parse, execute and have positive
labels, "favoring those that stress both PostgreSQL and DuckDB"; the authors'
script for that step is not public, so this is a reconstruction:

- PostgreSQL estimate and actual: EXPLAIN (ANALYZE, VERBOSE, FORMAT JSON) of
  the COUNT(*) query, first plan node below aggregate/wrapper nodes, as in
  scripts/run_postgres_workload.py (parallel workers off).
- DuckDB estimate: EXPLAIN (FORMAT JSON), first node below aggregate/projection
  nodes, its "Estimated Cardinality"; actual from executing the COUNT(*).
- q-error = max(act/est, est/act) with both floored at 1.
- --rule rank-sum (default): within each query, rank the eligible
  candidates by log10 q-error separately per engine (percentile ranks,
  ties averaged) and choose the largest sum, so both engines weigh equally
  whatever their error scales. --rule min: largest min(log10 q-error PG,
  log10 q-error DuckDB). --rule sum: largest sum of the two logs.
  Ties broken by similarity to the source literals, then fewer changed
  slots, then the miner's rank. Candidates whose engines disagree on the
  count, that fail, or that return zero rows are never chosen.
- --reselect <audit.csv>: choose again from an earlier run's measurements
  (no database work), e.g. to switch rules.

Writes <out-dir>/<workload>/<query>.sql and <out-dir>/<workload>_selection_audit.csv.
"""
from __future__ import annotations

import argparse
import atexit
import csv
import json
import math
import shutil
import subprocess
import tempfile
import threading
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "generator"))

import duckdb  # noqa: E402
from run_job_queries_duckdb import _normalize_sql_for_duckdb  # noqa: E402
from run_postgres_workload import choose_target_node, extract_json, q_error, strip_to_count  # noqa: E402

DUCKDB_WRAPPERS = {
    "UNGROUPED_AGGREGATE", "SIMPLE_AGGREGATE", "HASH_GROUP_BY", "PERFECT_HASH_GROUP_BY",
    "PROJECTION", "ORDER_BY", "TOP_N", "LIMIT", "STREAMING_LIMIT",
}


def private_temp_dir() -> str:
    """A DuckDB temp_directory for one connection.

    By default every process that opens the same database file spills to
    <file>.tmp/ under the same file names; processes running side by side
    then share and overwrite each other's spill blocks (read errors, wrong
    counts, hangs: at SF10 a 11 s count hung for hours).
    """
    path = tempfile.mkdtemp(prefix="duckdb_spill_")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def pg_explain(container: str, db: str, user: str, sql: str, timeout_sec: int, *, analyze: bool = True) -> tuple[float | None, float]:
    """(actual, estimate) at the target node; actual is None with analyze=False (plain EXPLAIN)."""
    count_sql = strip_to_count(sql)
    script = (
        f"SET statement_timeout = '{timeout_sec * 1000}ms'; SET max_parallel_workers_per_gather = 0; "
        f"EXPLAIN ({'ANALYZE, ' if analyze else ''}VERBOSE, FORMAT JSON) {count_sql};"
    )
    proc = subprocess.run(
        ["docker", "exec", "-i", container, "psql", "-X", "-v", "ON_ERROR_STOP=1", "-P", "pager=off", "-tAq",
         "-U", user, "-d", db, "-c", script],
        capture_output=True, text=True, timeout=timeout_sec + 30, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip()[:300])
    plan = extract_json(proc.stdout)[0]["Plan"]
    target = choose_target_node(plan)
    if not analyze:
        return None, float(target.get("Plan Rows") or 0.0)
    actual = float(target.get("Actual Rows") or 0.0) * float(target.get("Actual Loops") or 1.0)
    return actual, float(target.get("Plan Rows") or 0.0)


def duckdb_target(node: dict[str, Any]) -> dict[str, Any]:
    queue = [node]
    while queue:
        current = queue.pop(0)
        if str(current.get("name", "")).strip().upper() not in DUCKDB_WRAPPERS:
            return current
        queue[:0] = current.get("children", [])
    return node


def duckdb_explain(con: duckdb.DuckDBPyConnection, sql: str, timeout_sec: int = 900) -> tuple[float, float]:
    count_sql = _normalize_sql_for_duckdb(strip_to_count(sql))
    plan = json.loads(con.execute("EXPLAIN (FORMAT JSON) " + count_sql).fetchall()[0][1])
    target = duckdb_target(plan[0] if isinstance(plan, list) else plan)
    raw = (target.get("extra_info") or {}).get("Estimated Cardinality")
    estimate = float(str(raw).replace("~", "")) if raw not in (None, "") else 0.0
    timer = threading.Timer(timeout_sec, con.interrupt)
    timer.start()
    try:
        actual = float(con.execute(count_sql).fetchone()[0])
    finally:
        timer.cancel()
    return actual, estimate


def _log_qerrors(rec: dict[str, Any]) -> tuple[float, float]:
    return math.log10(max(1.0, float(rec["pg_qerror"]))), math.log10(max(1.0, float(rec["duckdb_qerror"])))


def _percentile_ranks(values: list[float]) -> list[float]:
    """Rank / n with ties averaged (as pandas rank(pct=True))."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j + 2) / 2.0 / len(values)
        i = j + 1
    return ranks


def score_candidates(eligible: list[dict[str, Any]], rule: str) -> None:
    """Set rec["score"] for one query's eligible candidates (higher = chosen)."""
    logs = [_log_qerrors(rec) for rec in eligible]
    if rule == "min":
        scores = [min(pg, dk) for pg, dk in logs]
    elif rule == "sum":
        scores = [pg + dk for pg, dk in logs]
    else:
        pg_ranks = _percentile_ranks([pg for pg, _ in logs])
        dk_ranks = _percentile_ranks([dk for _, dk in logs])
        scores = [a + b for a, b in zip(pg_ranks, dk_ranks)]
    for rec, score in zip(eligible, scores):
        rec["score"] = score


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--workload", required=True, help="Output subdirectory name, e.g. job, job_light, job_complex.")
    ap.add_argument("--duckdb", required=True)
    ap.add_argument("--pg-db", required=True)
    ap.add_argument("--pg-container", default="pg_bench")
    ap.add_argument("--pg-user", default="postgres")
    ap.add_argument("--timeout-sec", type=int, default=600)
    ap.add_argument(
        "--pg-timeout-fallback", action="store_true",
        help="When Postgres EXPLAIN ANALYZE times out, use its plain EXPLAIN estimate and the exact DuckDB count as "
        "the actual (they agree wherever both finish) instead of dropping the candidate; marked pg_actual_source=duckdb.",
    )
    ap.add_argument("--duckdb-timeout-sec", type=int, default=900)
    ap.add_argument("--duckdb-threads", type=int, default=0, help="0 = DuckDB default (all cores).")
    ap.add_argument("--duckdb-memory-limit", default="", help="e.g. 2GB; empty = DuckDB default.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rule", choices=["rank-sum", "min", "sum"], default="rank-sum")
    ap.add_argument("--reselect", default=None, help="Earlier *_selection_audit.csv: choose again without measuring.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / args.workload).mkdir(parents=True, exist_ok=True)
    audit: list[dict[str, Any]] = []
    by_query: dict[str, list[dict[str, Any]]] = {}
    if args.reselect:
        for rec in csv.DictReader(open(args.reselect, encoding="utf-8")):
            rec["chosen"] = ""
            by_query.setdefault(rec["query_id"], []).append(rec)
            audit.append(rec)
        rows = []
    else:
        rows = list(csv.DictReader(open(args.candidates, encoding="utf-8")))
    con = duckdb.connect(args.duckdb, read_only=True, config={"temp_directory": private_temp_dir()}) if rows else None
    if con is not None and args.duckdb_threads > 0:
        con.execute(f"SET threads TO {args.duckdb_threads}")
    if con is not None and args.duckdb_memory_limit:
        con.execute(f"SET memory_limit = '{args.duckdb_memory_limit}'")
    for row in rows:
        if row.get("error") or row.get("structure_guard_passed") != "True":
            continue
        sql = Path(row["sql_path"]).read_text(encoding="utf-8")
        rec: dict[str, Any] = {**row, "status": "ok"}
        try:
            rec["pg_actual_source"] = "postgres"
            try:
                pg_act, pg_est = pg_explain(args.pg_container, args.pg_db, args.pg_user, sql, args.timeout_sec)
            except RuntimeError as exc:
                if not (args.pg_timeout_fallback and "statement timeout" in str(exc).lower()):
                    raise
                _, pg_est = pg_explain(args.pg_container, args.pg_db, args.pg_user, sql, args.timeout_sec, analyze=False)
                pg_act = None
                rec["pg_actual_source"] = "duckdb"
            dk_act, dk_est = duckdb_explain(con, sql, args.duckdb_timeout_sec)
            if pg_act is None:
                pg_act = dk_act
            rec.update(pg_actual=pg_act, pg_estimate=pg_est, duckdb_actual=dk_act, duckdb_estimate=dk_est,
                       pg_qerror=q_error(pg_act, max(pg_est, 1.0)), duckdb_qerror=q_error(dk_act, max(dk_est, 1.0)))
            if pg_act <= 0:
                rec["status"] = "zero_rows"
            elif pg_act != dk_act:
                rec["status"] = "engine_count_mismatch"
            rec["score"] = min(math.log10(rec["pg_qerror"]), math.log10(rec["duckdb_qerror"]))
        except Exception as exc:  # keep going; the candidate just is not eligible
            rec.update(status="error", error=str(exc)[:300], score=float("-inf"))
        by_query.setdefault(row["query_id"], []).append(rec)
        audit.append(rec)
        print(f"{row['query_id']} rank {row['rank']}: {rec['status']} score={rec.get('score')}", flush=True)

    chosen_ids = set()
    for query_id, recs in by_query.items():
        eligible = [r for r in recs if r["status"] == "ok"]
        if not eligible:
            print(f"{query_id}: no eligible candidate", flush=True)
            continue
        score_candidates(eligible, args.rule)
        best = max(eligible, key=lambda r: (r["score"], float(r["similarity"]), -int(r["changed_slots"]), -int(r["rank"])))
        best["chosen"] = True
        chosen_ids.add(query_id)
        Path(out_dir / args.workload / f"{query_id}.sql").write_text(
            Path(best["sql_path"]).read_text(encoding="utf-8"), encoding="utf-8"
        )

    fields = ["query_id", "rank", "chosen", "status", "exact_count", "pg_actual_source", "pg_actual", "pg_estimate", "pg_qerror",
              "duckdb_actual", "duckdb_estimate", "duckdb_qerror", "score", "similarity", "changed_slots",
              "sql_path", "error"]
    with open(out_dir / f"{args.workload}_selection_audit.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for rec in audit:
            writer.writerow({k: rec.get(k, "") for k in fields})
    print(f"{args.workload}: chose {len(chosen_ids)} of {len(by_query)} queries with candidates (rule {args.rule})")


if __name__ == "__main__":
    main()
