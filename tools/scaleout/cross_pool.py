"""Candidate pool from literal combinations that occur at both scales (M6 joint fallback).

The M6 miner searches literal values on one dataset and only checks the other. For queries
that pin names (a title, a character, a company, a person) it found no version with rows at
both SF1 and SF10, because a combination built from one world's rows rarely exists in the
other, independently generated world; yet many single values exist at both scales.

This builds the pool from combinations taken from both worlds: the same slots, literal kinds
and pattern forms as the miner (equality value, first IN value, LIKE 'first-token%' /
'%token%' / '%last-token', BETWEEN window of the original width, value for > and <), where
each combination comes from a row satisfying the query at SF1 and a row at SF10 (relaxed
query: changed slots set to TRUE, the slot values grouped DISTINCT, intersected across the two
DuckDB files). Stage 1 changes the equality and IN slots on columns with more than 1000
distinct values (names, titles, keywords, notes) and any slot whose original literal matches
nothing at one scale; stage 2 also every other slot on such a column (LIKE patterns on names,
titles, notes, info); stage 3 every changeable slot. A stage runs only while the pool is short
of the pool size. Of two OR-ed slots on the same column that would get the same pattern, the
second keeps its original literal (the first branch already gives the row). Each candidate keeps the structure fingerprint and
is checked to have a row on both DuckDB files; candidates are ranked by the miner's similarity
score (fewest changed slots first on ties).

Writes <out>/candidates.csv (miner format, exact_count empty) and <out>/<q>/NN.sql, for
select_joint.py --pool, which then counts and selects exactly as for the other queries.
Usage: cross_pool.py --query <q.sql> --sf1 <imdb.duckdb> --sf10 <imdb.duckdb> --out <dir>
       [--pool 64] [--threads 16] [--memory-limit 48GB] [--timeout-sec 1800]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/mscn/vendor"))
import exact_job_benchmark as m  # noqa: E402  (the miner: slot parser, rendering, similarity)

HIGH_CARD = 1000


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def like_form(slot: m.Slot) -> str:
    shape = json.loads(slot.wildcard_shape or "{}")
    s, e = shape.get("starts_wild"), shape.get("ends_wild")
    return "contains" if s and e else "prefix" if e else "suffix" if s else "exact"


def changeable(slot: m.Slot) -> bool:
    op = slot.operator.upper()
    if slot.kind == "like":
        return "NOT" not in op
    if slot.kind == "in":
        return "NOT" not in op and slot.literals[0].kind == "string"
    if slot.kind == "between":
        return True
    if slot.kind == "cmp":
        if slot.literals[0].kind == "string":
            return op == "="
        return op in {"=", ">", ">=", "<", "<="}
    return False


def key_expr(slot: m.Slot) -> str:
    """DuckDB expression of the value this slot's new literal is derived from."""
    x = slot.expr
    if slot.kind == "like":
        form = like_form(slot)
        orig_tokens = [t for t in re.split(r"[^A-Za-z0-9]+", m.sql_unquote(slot.literals[0].sql_text)) if t]
        n = min(3, max((len(t) for t in orig_tokens), default=3))
        if form == "contains":
            return f"NULLIF(regexp_extract({x}, '[A-Za-z0-9]{{{n},}}'), '')"
        if form == "prefix":
            return f"NULLIF(regexp_extract({x}, '^[A-Za-z0-9]+'), '')"
        if form == "suffix":
            return f"NULLIF(regexp_extract({x}, '[A-Za-z0-9]+$'), '')"
        return x
    if slot.kind in {"between", "cmp"} and slot.literals[0].kind == "number":
        return f"CAST({x} AS BIGINT)"
    return x


def render_values(slot: m.Slot, key) -> tuple[str, ...]:
    orig = m.original_slot_values(slot)
    if slot.kind == "like":
        form = like_form(slot)
        k = str(key)
        return (m.sql_quote({"contains": f"%{k}%", "prefix": f"{k}%", "suffix": f"%{k}"}.get(form, k)),)
    if slot.kind == "in":
        return (m.sql_quote(str(key)),) + orig[1:]
    if slot.kind == "between":
        width = max(0, int(round(float(orig[1]) - float(orig[0]))))
        return (str(int(key) - width), str(int(key)))
    if slot.literals[0].kind == "string":
        return (m.sql_quote(str(key)),)
    v = int(key)
    op = slot.operator
    return (str(v - 1 if op == ">" else v + 1 if op == "<" else v),)


class Duck:
    def __init__(self, sf1: str, sf10: str, threads: int, memory: str, timeout: int) -> None:
        self.con = duckdb.connect()
        tmp = tempfile.mkdtemp(prefix="cross_pool_")
        self.con.execute(f"SET temp_directory='{tmp}'; SET threads={threads}; SET memory_limit='{memory}'")
        self.con.execute(f"ATTACH '{sf1}' AS a (READ_ONLY); ATTACH '{sf10}' AS b (READ_ONLY)")
        self.timeout = timeout

    def run(self, sql: str, timeout: int | None = None):
        timer = threading.Timer(timeout or self.timeout, self.con.interrupt)
        timer.start()
        try:
            return self.con.execute(sql).fetchall()
        finally:
            timer.cancel()


def dn(text: str) -> str:
    """The miner's DuckDB spelling (aka_title alias AT -> aka_t)."""
    return m.normalize_sql_for_duckdb(text)


def tables(sql_nobom: str) -> dict[str, str]:
    return m.parse_alias_map(m.extract_from_where(dn(sql_nobom))[0])


def from_clause(sql_nobom: str, db: str) -> str:
    return "FROM " + ", ".join(f"{db}.{table} AS {alias}" for alias, table in tables(sql_nobom).items())


def alias_of(slot: m.Slot) -> str:
    return dn(slot.alias + ".")[:-1].lower()


def pred_has_row(d: Duck, sql_nobom: str, slot: m.Slot, db: str) -> bool:
    text = dn(sql_nobom[slot.span_start:slot.span_end])
    a = alias_of(slot)
    return bool(d.run(f"SELECT EXISTS (SELECT 1 FROM {db}.{tables(sql_nobom)[a]} AS {a} WHERE {text})")[0][0])


def common_combos(d: Duck, sql: str, slots: list[m.Slot], free: list[m.Slot]) -> list[tuple]:
    """Distinct key tuples of the relaxed query present at both scales."""
    nobom = sql.lstrip("﻿")
    relaxed = dn(m.render_sql(nobom, slots, {}, slot_overrides={s.index: "TRUE" for s in free}))
    _, where = m.extract_from_where(relaxed)
    amap = tables(nobom)
    keys = [dn(key_expr(s)) for s in free]
    for i, s in enumerate(free):  # per-slot values present at both scales (column level)
        a = alias_of(s)
        col = f"SELECT DISTINCT {keys[i]} AS k FROM <db>.{amap[a]} AS {a}"  # keys may hold regex braces
        d.run(f"CREATE OR REPLACE TEMP TABLE c{i} AS {col.replace('<db>', 'a')} INTERSECT {col.replace('<db>', 'b')}")
    sel = ", ".join(f"{k} AS k{i}" for i, k in enumerate(keys))
    nn = " AND ".join(f"{k} IS NOT NULL" for k in keys)

    def side(db: str, src: str) -> str:
        filt = " AND ".join(f"{k} IN (SELECT {src.replace('<i>', str(i))})" for i, k in enumerate(keys))
        return f"SELECT DISTINCT {sel} {from_clause(nobom, db)} WHERE ({where}) AND {nn} AND {filt}"

    t0 = time.time()
    d.run(f"CREATE OR REPLACE TEMP TABLE s1 AS {side('a', 'k FROM c<i>')}")
    n1 = d.run("SELECT count(*) FROM s1")[0][0]
    log(f"  sf1: {n1} combinations ({time.time() - t0:.0f}s)")
    if not n1:
        return []
    d.run(f"CREATE OR REPLACE TEMP TABLE s10 AS {side('b', 'DISTINCT k<i> FROM s1')}")
    n10 = d.run("SELECT count(*) FROM s10")[0][0]
    rows = d.run("SELECT * FROM s1 INTERSECT SELECT * FROM s10")
    log(f"  sf10: {n10} combinations among those; in both: {len(rows)} ({time.time() - t0:.0f}s)")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", required=True)
    ap.add_argument("--sf1", required=True)
    ap.add_argument("--sf10", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--memory-limit", default="48GB")
    ap.add_argument("--timeout-sec", type=int, default=1800)
    args = ap.parse_args()

    qpath = Path(args.query)
    qid = qpath.stem
    sql = qpath.read_text(encoding="utf-8")
    nobom = sql.lstrip("﻿")
    slots = m.extract_slots(sql)
    checksum = m.structure_fingerprint(sql)
    d = Duck(args.sf1, args.sf10, args.threads, args.memory_limit, args.timeout_sec)
    nslots = m.extract_slots(nobom)  # same slots, spans without the BOM

    stage1, high, rest = [], [], []
    for s, sn in zip(slots, nslots):
        if not changeable(s):
            continue
        a = alias_of(sn)
        ndist = d.run(f"SELECT approx_count_distinct({dn(sn.expr)}) FROM a.{tables(nobom)[a]} AS {a}")[0][0]
        ok = pred_has_row(d, nobom, sn, "a") and pred_has_row(d, nobom, sn, "b")
        pins = s.kind == "in" or (s.kind == "cmp" and s.literals[0].kind == "string")
        (stage1 if (pins and ndist > HIGH_CARD) or not ok else high if ndist > HIGH_CARD else rest).append(s.index)
        log(f"slot {s.index} {s.expr} {s.operator} {m.original_slot_values(s)}: {ndist} distinct, "
            f"original matches at both: {ok} -> stage {1 if s.index in stage1 else 2 if s.index in high else 3}")

    candidates: dict[str, dict] = {}
    or_pairs = [(x.index, y.index) for x, y in zip(nslots, nslots[1:])
                if x.expr == y.expr and re.fullmatch(r"\s*OR\s*", nobom[x.span_end:y.span_start], re.I)]
    stages = [(1, stage1), (2, stage1 + high), (3, stage1 + high + rest)]
    for k, (stage, free_idx) in enumerate(stages):
        if not free_idx or (k and set(free_idx) == set(stages[k - 1][1])):
            continue
        if k and len(candidates) >= args.pool:
            break
        free_n = [nslots[i] for i in sorted(free_idx)]
        log(f"stage {stage}: changing {[s.expr for s in free_n]}")
        try:
            combos = common_combos(d, sql, nslots, free_n)
        except Exception as exc:
            log(f"  failed: {str(exc).splitlines()[0][:200]}")
            continue
        for combo in combos:
            state = {s.index: render_values(slots[s.index], k) for s, k in zip(free_n, combo)}
            state = {i: v for i, v in state.items() if v != m.original_slot_values(slots[i])}
            for x, y in or_pairs:
                if x in state and state.get(y) == state[x]:
                    del state[y]
            cand = m.render_sql(sql, slots, state)
            if cand in candidates or m.structure_fingerprint(cand) != checksum:
                continue
            candidates[cand] = {"state": state, "sim": m.state_similarity_score(slots, state),
                                "changed": m.state_change_count(slots, state)}

    ranked = sorted(candidates.items(), key=lambda kv: (-kv[1]["sim"], kv[1]["changed"], kv[0]))
    log(f"{len(ranked)} distinct candidate SQL texts; checking rows on both files, best first")
    out = Path(args.out)
    (out / qid).mkdir(parents=True, exist_ok=True)
    rows = []
    for cand, info in ranked:
        if len(rows) >= args.pool:
            break
        probe = m.normalize_sql_for_duckdb(m.strip_to_exists(cand.lstrip("﻿")))
        try:
            ok = True
            for db in ("a", "b"):
                d.con.execute(f"USE {db}")
                ok = ok and bool(d.run(probe, 600))
        except Exception as exc:
            log(f"  probe failed: {str(exc).splitlines()[0][:150]}")
            ok = False
        if not ok:
            log("  candidate without a row at one scale (skipped)")
            continue
        path = out / qid / f"{len(rows):02d}.sql"
        path.write_text(cand, encoding="utf-8")
        rows.append({"query_id": qid, "rank": len(rows), "sql_path": str(path), "exact_count": "",
                     "changed_slots": info["changed"], "similarity": round(info["sim"], 6),
                     "structure_guard_passed": True, "error": ""})
    with open(out / "candidates.csv", "w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=m.CANDIDATE_FIELDS)
        w.writeheader()
        w.writerows(rows)
    log(f"{qid}: {len(rows)} candidates with rows at both scales written to {out / 'candidates.csv'}")


if __name__ == "__main__":
    main()
