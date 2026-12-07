#!/usr/bin/env python3
"""Make an assembled joint workload distinct, from the selection audits (no new Postgres work).

    distinct_picks.py --workload-dir <assembled dir> --out <new dir> \
        --path-map /tmp/hollywood-runs=<local copy of the run folders> \
        --sf1-duckdb <sf1 text-typed imdb.duckdb> --sf10-duckdb <sf10 text-typed imdb.duckdb> \
        --sf10-patched-duckdb <patched sf10 text-typed imdb.duckdb>

Upstream variants of one template (JOB 2a-2d, JOB-Light 06-08, ...) differ only in literals, so
their candidate pools overlap, and select_joint's rank-sum can pick the same candidate for each.
A query moves when, in manifest order, an earlier query:
  - has the same SQL text (whitespace and a UTF-8 BOM ignored), or
  - has the same template (the SQL with string and number literals replaced) and the same
    (SF1, SF10) row counts as measured at selection, e.g. `production_year>1999` and `>2000`
    when no movie of that year matches.
A query that moves takes the best remaining candidate of its own joint audit (status ok on every
dataset; the joint audit's order: score, similarity, fewer changed slots, pool order) whose text and
(template, counts) are not taken by any query that stays or that moved before it. Its measurements
are the audit's; its counts are recounted with DuckDB on SF1, SF10 and the patched SF10 and
checked against the audit (SF10 without the patch, except for picks selected on the patched SF10).
When the patch changes a new pick's SF10 count, its SF10 count is labelled "duckdb", unless the
audit measured it in Postgres and --pg-recount (query,count: Postgres count(*) on the patched SF10)
has the same count.

Writes <out>/<wl>/<q>.sql (every query; unchanged ones byte-identical), <out>/manifest.csv
(same columns plus moved_for_distinctness, duplicate_of, pool_rank, order_in_audit),
<out>/distinct_audit.csv (one row per query that moved) and <out>/coverage.txt.
--path-map old=new (repeatable, first match wins) maps the node paths in the manifest and audits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "mscn" / "vendor"))

import duckdb  # noqa: E402
import exact_job_benchmark as ejb  # noqa: E402

LITERAL = re.compile(r"'(?:[^']|'')*'|\b\d+(?:\.\d+)?\b")
PATCH_SOURCES = {"text-patch", "patch"}  # assemble.py: selected with SF10 measured on the patched SF10


def norm(sql: str) -> str:
    return " ".join(sql.lstrip("﻿").split()).rstrip(";").strip()


def template(sql: str) -> str:
    return LITERAL.sub("?", norm(sql)).lower()


def audit_order(rec: dict[str, str]) -> tuple[float, float, int, int]:
    """select_joint's choice key (largest first)."""
    return float(rec["score"]), float(rec["similarity"]), -int(rec["changed_slots"]), -int(rec["rank"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workload-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--path-map", action="append", default=[])
    ap.add_argument("--sf1-duckdb", required=True)
    ap.add_argument("--sf10-duckdb", required=True)
    ap.add_argument("--sf10-patched-duckdb", required=True)
    ap.add_argument("--duckdb-threads", type=int, default=8)
    ap.add_argument("--duckdb-memory-limit", default="8GB")
    ap.add_argument("--timeout-sec", type=int, default=3600)
    ap.add_argument("--pg-recount", help="CSV query,count: Postgres count(*) on the patched SF10.")
    args = ap.parse_args()
    maps = [spec.split("=", 1) for spec in args.path_map]
    pg = {r["query"]: int(r["count"]) for r in csv.DictReader(open(args.pg_recount))} if args.pg_recount else {}

    def local(path: str) -> Path:
        for old, new in maps:
            if path == old or path.startswith(old.rstrip("/") + "/"):
                return Path(new + path[len(old):])
        return Path(path)

    src = Path(args.workload_dir)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; give a new directory")
    rows = list(csv.DictReader(open(src / "manifest.csv", encoding="utf-8")))

    # current picks, with their audits
    cur = {}
    for r in rows:
        key = f"{r['workload']}/{r['query']}"
        text = (src / r["workload"] / f"{r['query']}.sql").read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != r["sha256"]:
            raise SystemExit(f"{key}: sha256 differs from the manifest")
        sel_dir = local(r["selected_from"]).parent.parent
        audit = list(csv.DictReader(open(sel_dir / f"{r['workload']}_joint_audit.csv", encoding="utf-8")))
        chosen = [a for a in audit if a["chosen"].lower() in ("1", "true", "yes")]
        if len(chosen) != 1 or norm(local(chosen[0]["sql_path"]).read_text(encoding="utf-8")) != norm(text):
            raise SystemExit(f"{key}: the audit's chosen row is not the assembled SQL")
        counts = (int(float(chosen[0]["sf1_actual"])), int(float(chosen[0]["sf10_actual"])))
        cur[key] = {"row": r, "text": text, "tpl": template(text), "counts": counts, "audit": audit}

    # phase 1: queries that stay
    texts: dict[str, str] = {}
    tpl_counts: dict[tuple[str, tuple[int, int]], str] = {}
    movers: list[tuple[str, str]] = []
    for key, c in cur.items():
        clash = texts.get(norm(c["text"])) or tpl_counts.get((c["tpl"], c["counts"]))
        if clash:
            movers.append((key, clash))
        else:
            texts[norm(c["text"])] = key
            tpl_counts[(c["tpl"], c["counts"])] = key

    # phase 2: best remaining candidate of the query's own audit
    moved: dict[str, dict] = {}
    for key, clash in movers:
        c = cur[key]
        ok = sorted((a for a in c["audit"] if a["status"] == "ok" and a["score"] != ""), key=audit_order, reverse=True)
        for pos, a in enumerate(ok, 1):
            text = local(a["sql_path"]).read_text(encoding="utf-8")
            if template(text) != c["tpl"]:
                raise SystemExit(f"{key}: audit candidate rank {a['rank']} has another template")
            counts = (int(float(a["sf1_actual"])), int(float(a["sf10_actual"])))
            if norm(text) in texts or (c["tpl"], counts) in tpl_counts:
                continue
            texts[norm(text)] = key
            tpl_counts[(c["tpl"], counts)] = key
            moved[key] = {"audit_row": a, "text": text, "counts": counts, "duplicate_of": clash,
                          "order_in_audit": f"{pos} of {len(ok)}"}
            break
        else:
            raise SystemExit(f"{key}: no distinct candidate among {len(ok)} valid ones")
        print(f"{key}: duplicate of {clash}; takes pool rank {a['rank']} ({pos} of {len(ok)} by score)", flush=True)

    # recount the new picks
    files = {"sf1": args.sf1_duckdb, "sf10": args.sf10_duckdb, "sf10_patched": args.sf10_patched_duckdb}
    spill = tempfile.mkdtemp(prefix="duckdb_spill_")
    try:
        for label, path in files.items():
            con = duckdb.connect(path, read_only=True, config={"temp_directory": spill})
            con.execute(f"SET threads={args.duckdb_threads}; SET memory_limit='{args.duckdb_memory_limit}'")
            for key, m in moved.items():
                sql = ejb.normalize_sql_for_duckdb(ejb.strip_to_count(m["text"].lstrip("﻿")))
                timer = threading.Timer(args.timeout_sec, con.interrupt)
                timer.start()
                try:
                    m[label] = int(con.execute(sql).fetchone()[0])
                finally:
                    timer.cancel()
            con.close()
            print(f"recounted {len(moved)} on {label}", flush=True)
    finally:
        shutil.rmtree(spill, ignore_errors=True)

    # write
    fields = list(rows[0]) + ["moved_for_distinctness", "duplicate_of", "pool_rank", "order_in_audit"]
    audit_rows = []
    for wl in sorted({r["workload"] for r in rows}):
        (out / wl).mkdir(parents=True)
    new_rows = []
    for key, c in cur.items():
        r = dict(c["row"], moved_for_distinctness="", duplicate_of="", pool_rank="", order_in_audit="")
        if key not in moved:
            shutil.copy2(src / r["workload"] / f"{r['query']}.sql", out / r["workload"] / f"{r['query']}.sql")
            new_rows.append(r)
            continue
        m, a = moved[key], moved[key]["audit_row"]
        sf10_audit = m["sf10_patched"] if r["source"] in PATCH_SOURCES else m["sf10"]
        if m["sf1"] != m["counts"][0] or sf10_audit != m["counts"][1]:
            raise SystemExit(f"{key}: recount {m['sf1']}/{m['sf10']}/{m['sf10_patched']} does not match the audit {m['counts']}")
        if m["sf10_patched"] == sf10_audit:
            sf10_by = a["sf10_pg_actual_source"]
        else:
            sf10_by = "postgres" if a["sf10_pg_actual_source"] == "postgres" and pg.get(key) == m["sf10_patched"] else "duckdb"
        (out / r["workload"] / f"{r['query']}.sql").write_text(m["text"], encoding="utf-8")
        r.update({"sha256": hashlib.sha256(m["text"].encode()).hexdigest(),
                  "sf1_rows": m["sf1"], "sf1_measured_by": a["sf1_pg_actual_source"],
                  "sf10_rows": m["sf10_patched"], "sf10_measured_by": sf10_by, "sf10_rows_unpatched": m["sf10"],
                  "selected_from": a["sql_path"], "moved_for_distinctness": "yes", "duplicate_of": m["duplicate_of"],
                  "pool_rank": a["rank"], "order_in_audit": m["order_in_audit"]})
        new_rows.append(r)
        old = c["row"]
        audit_rows.append({"query": key, "duplicate_of": m["duplicate_of"],
                           "reason": "same SQL" if norm(c["text"]) == norm(cur[m["duplicate_of"]]["text"]) else "same template and counts",
                           "old_sha256": old["sha256"], "new_sha256": r["sha256"], "pool_rank": a["rank"],
                           "order_in_audit": m["order_in_audit"], "score": a["score"],
                           "best_score": max(float(x["score"]) for x in c["audit"] if x["status"] == "ok" and x["score"] != ""),
                           "old_sf1_rows": old["sf1_rows"], "old_sf10_rows": old["sf10_rows"],
                           "sf1_rows": m["sf1"], "sf10_rows": m["sf10_patched"], "sf10_rows_unpatched": m["sf10"],
                           "audit": str(local(r["selected_from"]).parent.parent.parent / f"{r['workload']}_joint_audit.csv")})
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(new_rows)
    with open(out / "distinct_audit.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]) if audit_rows else ["query"])
        writer.writeheader()
        writer.writerows(audit_rows)
    coverage = []
    for wl in dict.fromkeys(r["workload"] for r in rows):
        n = sum(1 for r in new_rows if r["workload"] == wl)
        coverage.append(f"{wl}: {n} of {n}")
    (out / "coverage.txt").write_text("\n".join(coverage) + "\n", encoding="utf-8")
    distinct = len({norm((out / r['workload'] / f"{r['query']}.sql").read_text(encoding='utf-8')) for r in new_rows})
    print(f"{len(moved)} moved; {distinct} distinct SQL texts of {len(new_rows)}", flush=True)


if __name__ == "__main__":
    main()
