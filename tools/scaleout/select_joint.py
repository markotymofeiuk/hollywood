#!/usr/bin/env python3
"""Stage 2 for one SQL text at several scales: pick, per query, the candidate
that is valid on every dataset and stresses both engines on all of them.

    select_joint.py --workload job --query-id 1a \
        --pool <miner out>/candidates/<ds>/candidates.csv [--pool ...] \
        --dataset sf10=<sf10 imdb.duckdb>,hollywood_sf10 \
        --dataset sf1=<sf1 imdb.duckdb>,hollywood_sf1 --out-dir <dir> [select_literals options]

1. Pool: the query's candidates from every --pool file (miner candidates.csv or
   an earlier *_selection_audit.csv; both carry sql_path, similarity and
   changed_slots), deduplicated by SQL text in --pool order, copied to
   <out>/pool/<query>/NN.sql.
2. A DuckDB has-row probe of every pooled candidate on every dataset; a
   candidate without rows on one of them is dropped before the slow Postgres
   work (status empty_on_<name> in the joint audit).
3. select_literals.py measures the rest on each dataset exactly as for a single
   dataset (Postgres EXPLAIN ANALYZE, DuckDB estimate and count, engines must
   agree, count > 0): <out>/<name>/<workload>_selection_audit.csv.
4. Choice: candidates "ok" on every dataset; within the query, rank log10
   q-errors separately per dataset and engine (percentile ranks, ties
   averaged) and take the largest sum, so every (dataset, engine) weighs
   equally; ties by similarity to the source literals, then fewer changed
   slots, then pool order. With one dataset this is select_literals'
   rank-sum rule.

--reuse <name>=<dir> takes <dir>/<workload>_selection_audit.csv as dataset <name>'s step-3
measurements (an earlier select_literals run over the same pool, e.g. one split into parts and
merged) instead of measuring again; every reused row's SQL must equal the pooled candidate's.

Writes <out>/<workload>/<query>.sql and <out>/<workload>_joint_audit.csv.
"""
from __future__ import annotations

import argparse
import atexit
import csv
import glob
import math
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "generator"))
sys.path.insert(0, str(ROOT / "tools" / "scaleout"))

import duckdb  # noqa: E402
from run_job_queries_duckdb import _normalize_sql_for_duckdb  # noqa: E402
from select_literals import _percentile_ranks  # noqa: E402

ENGINES = ("pg", "duckdb")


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


def strip_to_exists(sql: str) -> str:
    """The miner's has-row probe (exact_job_benchmark.strip_to_exists)."""
    from_match = re.search(r"\bFROM\b", sql, re.I)
    if not from_match:
        raise ValueError("Could not find FROM clause")
    return "SELECT 1 " + sql[from_match.start():].strip().rstrip(";") + " LIMIT 1"


def has_row(con: duckdb.DuckDBPyConnection, sql: str, timeout_sec: int) -> bool:
    timer = threading.Timer(timeout_sec, con.interrupt)
    timer.start()
    try:
        return con.execute(_normalize_sql_for_duckdb(strip_to_exists(sql))).fetchone() is not None
    finally:
        timer.cancel()


def norm_sql(sql: str) -> str:
    return " ".join(sql.split())


def gather_pool(paths: list[str], query_id: str) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    for spec in paths:
        for path in sorted(glob.glob(spec)) or [spec]:
            if not Path(path).exists():
                continue
            for row in csv.DictReader(open(path, encoding="utf-8")):
                if row.get("query_id") != query_id or row.get("error"):
                    continue
                if row.get("structure_guard_passed", "True") != "True":
                    continue
                sql_path = Path(row["sql_path"])
                if not sql_path.exists():
                    continue
                sql = sql_path.read_text(encoding="utf-8")
                key = norm_sql(sql)
                if key in seen:
                    continue
                seen.add(key)
                pool.append({"sql": sql, "origin": f"{path}#{row.get('rank', '')}",
                             "similarity": row["similarity"], "changed_slots": row["changed_slots"]})
    return pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workload", required=True)
    ap.add_argument("--query-id", required=True)
    ap.add_argument("--pool", action="append", required=True, help="candidates.csv or audit CSV (glob allowed); repeatable.")
    ap.add_argument("--dataset", action="append", required=True, help="name=<imdb.duckdb>,<postgres db>; repeatable.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pg-container", default="pg_bench")
    ap.add_argument("--timeout-sec", type=int, default=60)
    ap.add_argument("--duckdb-timeout-sec", type=int, default=900)
    ap.add_argument("--duckdb-threads", type=int, default=0)
    ap.add_argument("--duckdb-memory-limit", default="")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--reuse", action="append", default=[], help="name=<dir>: earlier measurements for dataset name.")
    args = ap.parse_args()

    datasets: list[tuple[str, str, str]] = []
    for spec in args.dataset:
        name, rest = spec.split("=", 1)
        duck, db = rest.rsplit(",", 1)
        datasets.append((name, duck, db))
    reuse = dict(spec.split("=", 1) for spec in args.reuse)
    out = Path(args.out_dir)
    wl, qid = args.workload, args.query_id
    (out / wl).mkdir(parents=True, exist_ok=True)

    pool = gather_pool(args.pool, qid)
    pool_dir = out / "pool" / qid
    pool_dir.mkdir(parents=True, exist_ok=True)
    for rank, rec in enumerate(pool):
        rec["rank"] = rank
        rec["sql_path"] = str(pool_dir / f"{rank:02d}.sql")
        Path(rec["sql_path"]).write_text(rec["sql"], encoding="utf-8")
        rec["status"] = "ok"

    # 2. has-row probes on every dataset (cheap; drops candidates before Postgres work)
    for name, duck, _ in datasets:
        con = duckdb.connect(duck, read_only=True, config={"temp_directory": private_temp_dir()})
        if args.duckdb_threads > 0:
            con.execute(f"SET threads TO {args.duckdb_threads}")
        if args.duckdb_memory_limit:
            con.execute(f"SET memory_limit = '{args.duckdb_memory_limit}'")
        for rec in pool:
            if rec["status"] != "ok":
                continue
            try:
                if not has_row(con, rec["sql"], args.duckdb_timeout_sec):
                    rec["status"] = f"empty_on_{name}"
            except Exception as exc:
                rec["status"] = f"probe_error_on_{name}"
                rec["error"] = str(exc).splitlines()[0][:200]
        con.close()
    live = [rec for rec in pool if rec["status"] == "ok"]
    print(f"{wl}/{qid}: pool {len(pool)}, nonempty on all {len(datasets)} datasets: {len(live)}", flush=True)

    # 3. per-dataset measurements with select_literals.py (unchanged procedure)
    cand_csv = out / "pool" / f"{qid}_candidates.csv"
    with open(cand_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "rank", "sql_path", "exact_count", "changed_slots",
                                                    "similarity", "structure_guard_passed", "error"])
        writer.writeheader()
        for rec in live:
            writer.writerow({"query_id": qid, "rank": rec["rank"], "sql_path": rec["sql_path"], "exact_count": "",
                             "changed_slots": rec["changed_slots"], "similarity": rec["similarity"],
                             "structure_guard_passed": "True", "error": ""})
    measured: dict[str, dict[int, dict[str, str]]] = {}
    for name, duck, db in datasets:
        if not live:
            break
        ds_out = out / name
        if name in reuse:
            audit = Path(reuse[name]) / f"{wl}_selection_audit.csv"
            measured[name] = {int(r["rank"]): r for r in csv.DictReader(open(audit, encoding="utf-8")) if r["query_id"] == qid}
            for rec in live:
                r = measured[name].get(int(rec["rank"]))
                if r is not None and " ".join(Path(r["sql_path"]).read_text(encoding="utf-8").split()) != " ".join(rec["sql"].split()):
                    raise SystemExit(f"{wl}/{qid}: reused {name} measurement for rank {rec['rank']} is for other SQL")
            for rec in live:
                r = measured[name].get(int(rec["rank"]))
                if r is None or r["status"] != "ok":
                    rec["status"] = f"{r['status'] if r else 'unmeasured'}_on_{name}"
            live = [rec for rec in live if rec["status"] == "ok"]
            print(f"{wl}/{qid}: {name} measurements reused from {audit}", flush=True)
            continue
        cmd = [args.python, str(ROOT / "tools/scaleout/select_literals.py"), "--candidates", str(cand_csv),
               "--workload", wl, "--duckdb", duck, "--pg-db", db, "--pg-container", args.pg_container,
               "--out-dir", str(ds_out), "--timeout-sec", str(args.timeout_sec), "--pg-timeout-fallback",
               "--duckdb-timeout-sec", str(args.duckdb_timeout_sec), "--duckdb-threads", str(args.duckdb_threads)]
        if args.duckdb_memory_limit:
            cmd += ["--duckdb-memory-limit", args.duckdb_memory_limit]
        with open(out / f"select_{name}.log", "w", encoding="utf-8") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        if rc != 0:
            raise SystemExit(f"{wl}/{qid}: select_literals on {name} exited {rc} (see {out}/select_{name}.log)")
        audit = ds_out / f"{wl}_selection_audit.csv"
        measured[name] = {int(r["rank"]): r for r in csv.DictReader(open(audit, encoding="utf-8")) if r["query_id"] == qid}
        for rec in live:
            r = measured[name].get(int(rec["rank"]))
            if r is None or r["status"] != "ok":
                rec["status"] = f"{r['status'] if r else 'unmeasured'}_on_{name}"
        live = [rec for rec in live if rec["status"] == "ok"]

    # 4. joint rank-sum
    if live:
        cols = []
        for name, _, _ in datasets:
            for eng in ENGINES:
                values = [math.log10(max(1.0, float(measured[name][rec["rank"]][f"{eng}_qerror"]))) for rec in live]
                cols.append(_percentile_ranks(values))
        for i, rec in enumerate(live):
            rec["score"] = sum(col[i] for col in cols)
        best = max(live, key=lambda r: (r["score"], float(r["similarity"]), -int(r["changed_slots"]), -int(r["rank"])))
        best["chosen"] = True
        (out / wl / f"{qid}.sql").write_text(best["sql"], encoding="utf-8")
        print(f"{wl}/{qid}: chose pool rank {best['rank']} of {len(live)} valid on all datasets ({best['origin']})", flush=True)
    else:
        print(f"{wl}/{qid}: NO CANDIDATE VALID ON ALL DATASETS", flush=True)

    fields = ["query_id", "rank", "chosen", "status", "score", "similarity", "changed_slots", "origin", "sql_path", "error"]
    for name, _, _ in datasets:
        fields += [f"{name}_{k}" for k in ("actual", "pg_actual_source", "pg_estimate", "pg_qerror", "duckdb_estimate", "duckdb_qerror")]
    with open(out / f"{wl}_joint_audit.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rec in pool:
            row = {k: rec.get(k, "") for k in fields}
            row["query_id"] = qid
            for name, _, _ in datasets:
                m = measured.get(name, {}).get(rec["rank"])
                if m:
                    row.update({f"{name}_actual": m["duckdb_actual"], f"{name}_pg_actual_source": m["pg_actual_source"],
                                f"{name}_pg_estimate": m["pg_estimate"], f"{name}_pg_qerror": m["pg_qerror"],
                                f"{name}_duckdb_estimate": m["duckdb_estimate"], f"{name}_duckdb_qerror": m["duckdb_qerror"]})
            writer.writerow(row)


if __name__ == "__main__":
    main()
