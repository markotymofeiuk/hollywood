"""Copy one movie, with everything that hangs off it, from one IMDb-schema database into another.

Why: JOB 29a/29b pin an exact title AND an exact character name. In the generated data every
character name belongs to one movie and SF1 and SF10 share no (title, character) pair, so no
literal choice gives these templates rows at both scales. Copying one SF1 movie into SF10 does.

build: reads the movie from the source DuckDB file (SF1, text-typed), the id maxima and lookups from
the target DuckDB file (SF10), and writes to <out>:
  patch.sql            INSERT statements (plain SQL; Postgres and DuckDB both run it), one transaction
  undo.sql             DELETE of the new id ranges
  csv/<table>.csv      the same rows in the generator's CSV layout (header, empty = NULL), to append
                       to the CSV export
  patch.json           source movie, target id maxima before, new id ranges, row counts, reused
                       companies/keywords, sha256 of patch.sql
New ids start above the target's maximum per table, so the patch only adds rows.
Copied: the title row; the movie's aka_title, cast_info, complete_cast, movie_companies, movie_info,
movie_info_idx and movie_keyword rows; the cast's people (name, with all their aka_name and
person_info rows) and character names (char_name) as new rows; companies and keywords the target
lacks (a company is reused when the target has one with the same name and country code, a keyword
when the text matches). Not copied: movie_link rows (they point at source movies the target does
not have). The type tables (kind_type, info_type, role_type, comp_cast_type, company_type,
link_type) must be identical in source and target (checked).

apply: applies patch.sql to a DuckDB file or a Postgres database (in a Docker container) after
checking that the target's id maxima are the ones the patch was built for; a target that already
has the patch is reported and left alone. Then checks the row counts of the new id ranges.

Usage: copy_movie.py build --src <sf1 imdb.duckdb> --dst <sf10 imdb.duckdb> --movie-id <id> --out <dir>
       copy_movie.py apply --patch <dir> (--duckdb <imdb.duckdb> | --postgres <db> [--pg-container pg_bench])
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import duckdb

TYPE_TABLES = ["kind_type", "info_type", "role_type", "comp_cast_type", "company_type", "link_type"]
MOVIE_TABLES = ["aka_title", "cast_info", "complete_cast", "movie_companies", "movie_info", "movie_info_idx",
                "movie_keyword"]
# insert order: referenced rows first
TABLES = ["company_name", "keyword", "char_name", "name", "aka_name", "person_info", "title"] + MOVIE_TABLES


def lit(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool) or not isinstance(v, (int, str)):
        raise SystemExit(f"unexpected value type {type(v).__name__}: {v!r} (use the text-typed source file)")
    if isinstance(v, int):
        return str(v)
    if v == "" or "\x00" in v:
        raise SystemExit(f"empty or NUL string {v!r}: not representable in the CSV export")
    return "'" + v.replace("'", "''") + "'"


def columns(con, db: str, table: str) -> list[str]:
    rows = con.execute("SELECT column_name FROM duckdb_columns() WHERE database_name = ? AND table_name = ? "
                       "ORDER BY column_index", [db, table]).fetchall()
    return [r[0] for r in rows]


def build(args) -> None:
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    con = duckdb.connect()
    con.execute(f"ATTACH '{args.src}' AS s (READ_ONLY); ATTACH '{args.dst}' AS d (READ_ONLY)")
    for t in TYPE_TABLES:
        a = con.execute(f"SELECT * FROM s.{t} ORDER BY id").fetchall()
        b = con.execute(f"SELECT * FROM d.{t} ORDER BY id").fetchall()
        if a != b:
            raise SystemExit(f"type table {t} differs between source and target")
    cols = {t: columns(con, "s", t) for t in TABLES}
    for t in TABLES:
        if columns(con, "d", t) != cols[t]:
            raise SystemExit(f"{t}: columns differ between source and target")

    def fetch(t: str, where: str) -> list[dict]:
        return [dict(zip(cols[t], r)) for r in con.execute(f"SELECT * FROM s.{t} WHERE {where} ORDER BY id").fetchall()]

    mid = int(args.movie_id)
    title = fetch("title", f"id = {mid}")
    if len(title) != 1:
        raise SystemExit(f"movie {mid} not found")
    src = {"title": title}
    src.update({t: fetch(t, f"movie_id = {mid}") for t in MOVIE_TABLES})
    for r in src["title"] + src["aka_title"]:
        if r["episode_of_id"] is not None:
            raise SystemExit(f"movie {mid} is an episode (episode_of_id {r['episode_of_id']}); pick another")
    pids = sorted({r["person_id"] for r in src["cast_info"]})
    cids = sorted({r["person_role_id"] for r in src["cast_info"] if r["person_role_id"] is not None})
    ids = lambda xs: ", ".join(str(int(x)) for x in xs) or "NULL"  # noqa: E731
    src["name"] = fetch("name", f"id IN ({ids(pids)})")
    src["aka_name"] = fetch("aka_name", f"person_id IN ({ids(pids)})")
    src["person_info"] = fetch("person_info", f"person_id IN ({ids(pids)})")
    src["char_name"] = fetch("char_name", f"id IN ({ids(cids)})")
    company_ids = sorted({r["company_id"] for r in src["movie_companies"]})
    keyword_ids = sorted({r["keyword_id"] for r in src["movie_keyword"]})
    src_companies = fetch("company_name", f"id IN ({ids(company_ids)})")
    src_keywords = fetch("keyword", f"id IN ({ids(keyword_ids)})")
    links_out = con.execute(f"SELECT count(*) FROM s.movie_link WHERE movie_id = {mid}").fetchone()[0]
    links_in = con.execute(f"SELECT count(*) FROM s.movie_link WHERE linked_movie_id = {mid}").fetchone()[0]

    before = {t: con.execute(f"SELECT max(id) FROM d.{t}").fetchone()[0] for t in TABLES}
    nxt = {t: before[t] + 1 for t in TABLES}

    def new_id(t: str) -> int:
        nxt[t] += 1
        return nxt[t] - 1

    rows: dict[str, list[dict]] = {t: [] for t in TABLES}
    reused = {"company_name": {}, "keyword": {}}
    cmap, kmap = {}, {}
    for r in src_companies:
        hit = con.execute("SELECT min(id) FROM d.company_name WHERE name = ? AND country_code IS NOT DISTINCT FROM ?",
                          [r["name"], r["country_code"]]).fetchone()[0]
        if hit is not None:
            cmap[r["id"]] = hit
            reused["company_name"][r["id"]] = hit
        else:
            cmap[r["id"]] = new_id("company_name")
            rows["company_name"].append(dict(r, id=cmap[r["id"]]))
    for r in src_keywords:
        hit = con.execute("SELECT min(id) FROM d.keyword WHERE keyword = ?", [r["keyword"]]).fetchone()[0]
        if hit is not None:
            kmap[r["id"]] = hit
            reused["keyword"][r["id"]] = hit
        else:
            kmap[r["id"]] = new_id("keyword")
            rows["keyword"].append(dict(r, id=kmap[r["id"]]))

    def own(t: str, r: dict, **changes) -> dict:
        """Copy of r with a new id (imdb_id follows when it equals the id, as in the export)."""
        n = dict(r, id=new_id(t), **changes)
        if "imdb_id" in r and r["imdb_id"] == r["id"]:
            n["imdb_id"] = n["id"]
        rows[t].append(n)
        return n

    chmap = {r["id"]: own("char_name", r)["id"] for r in src["char_name"]}
    pmap = {r["id"]: own("name", r)["id"] for r in src["name"]}
    for r in src["aka_name"]:
        own("aka_name", r, person_id=pmap[r["person_id"]])
    for r in src["person_info"]:
        own("person_info", r, person_id=pmap[r["person_id"]])
    new_mid = own("title", src["title"][0])["id"]
    for r in src["aka_title"]:
        own("aka_title", r, movie_id=new_mid)
    for r in src["cast_info"]:
        role = r["person_role_id"]
        own("cast_info", r, movie_id=new_mid, person_id=pmap[r["person_id"]],
            person_role_id=None if role is None else chmap[role])
    for r in src["complete_cast"]:
        own("complete_cast", r, movie_id=new_mid)
    for r in src["movie_companies"]:
        own("movie_companies", r, movie_id=new_mid, company_id=cmap[r["company_id"]])
    for r in src["movie_info"]:
        own("movie_info", r, movie_id=new_mid)
    for r in src["movie_info_idx"]:
        own("movie_info_idx", r, movie_id=new_mid)
    for r in src["movie_keyword"]:
        own("movie_keyword", r, movie_id=new_mid, keyword_id=kmap[r["keyword_id"]])

    (out / "csv").mkdir(parents=True)
    head = (f"-- Copy of movie {mid} ({src['title'][0]['title']!r}) from {args.src}\n"
            f"-- into the database {args.dst} was built from; generated by tools/scaleout/copy_movie.py.\n"
            f"-- New ids start above the target's maxima (patch.json); undo.sql removes them.\n")
    sql = [head, "BEGIN;"]
    undo = [head, "BEGIN;"]
    ranges = {}
    for t in TABLES:
        if not rows[t]:
            continue
        lo, hi = rows[t][0]["id"], rows[t][-1]["id"]
        assert [r["id"] for r in rows[t]] == list(range(lo, hi + 1))
        ranges[t] = [lo, hi]
        values = ",\n".join("(" + ", ".join(lit(r[c]) for c in cols[t]) + ")" for r in rows[t])
        sql.append(f"INSERT INTO {t} ({', '.join(cols[t])}) VALUES\n{values};")
        undo.append(f"DELETE FROM {t} WHERE id BETWEEN {lo} AND {hi};")
        with open(out / "csv" / f"{t}.csv", "w", newline="", encoding="utf-8") as handle:
            w = csv.writer(handle)
            w.writerow(cols[t])
            w.writerows([["" if r[c] is None else r[c] for c in cols[t]] for r in rows[t]])
    sql.append("COMMIT;\n")
    undo.append("COMMIT;\n")
    text = "\n".join(sql)
    (out / "patch.sql").write_text(text, encoding="utf-8")
    (out / "undo.sql").write_text("\n".join(undo), encoding="utf-8")
    meta = {
        "source_db": args.src, "target_db": args.dst,
        "source_movie": {"id": mid, "title": src["title"][0]["title"],
                         "production_year": src["title"][0]["production_year"]},
        "target_movie_id": new_mid,
        "target_max_id_before": before,
        "id_ranges": ranges,
        "rows": {t: len(rows[t]) for t in TABLES if rows[t]},
        "reused": {k: {str(a): b for a, b in v.items()} for k, v in reused.items()},
        "not_copied": {"movie_link_from_movie": links_out, "movie_link_to_movie": links_in},
        "patch_sql_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (out / "patch.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("source_movie", "target_movie_id", "rows", "not_copied")}, indent=1))
    print(f"reused: {len(reused['company_name'])} companies, {len(reused['keyword'])} keywords")


class Target:
    def __init__(self, args) -> None:
        self.args = args
        self.con = duckdb.connect(args.duckdb) if args.duckdb else None

    def query(self, sql: str) -> list[tuple]:
        if self.con is not None:
            return self.con.execute(sql).fetchall()
        res = subprocess.run(["docker", "exec", self.args.pg_container, "psql", "-U", "postgres", "-d",
                              self.args.postgres, "-AtF", "\t", "-v", "ON_ERROR_STOP=1", "-c", sql],
                             capture_output=True, text=True, check=True)
        return [tuple(int(x) if x.lstrip("-").isdigit() else (None if x == "" else x) for x in line.split("\t"))
                for line in res.stdout.splitlines()]

    def run_script(self, text: str) -> None:
        if self.con is not None:
            self.con.execute(text)
            return
        subprocess.run(["docker", "exec", "-i", self.args.pg_container, "psql", "-U", "postgres", "-d",
                        self.args.postgres, "-q", "-v", "ON_ERROR_STOP=1", "-f", "-"],
                       input=text, text=True, check=True)


def apply(args) -> None:
    pdir = Path(args.patch)
    meta = json.loads((pdir / "patch.json").read_text(encoding="utf-8"))
    text = (pdir / "patch.sql").read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != meta["patch_sql_sha256"]:
        raise SystemExit("patch.sql does not match patch.json")
    tgt = Target(args)
    name = args.duckdb or f"postgres {args.postgres}"
    union = " UNION ALL ".join(f"SELECT '{t}', max(id) FROM {t}" for t in TABLES)
    maxima = {t: m for t, m in tgt.query(union)}
    after = {t: meta["id_ranges"][t][1] if t in meta["id_ranges"] else meta["target_max_id_before"][t] for t in TABLES}
    if maxima == after:
        print(f"{name}: patch already applied (id maxima match)")
    elif maxima == meta["target_max_id_before"]:
        tgt.run_script(text)
        print(f"{name}: patch applied")
    else:
        diff = {t: (maxima.get(t), meta["target_max_id_before"][t]) for t in TABLES
                if maxima.get(t) != meta["target_max_id_before"][t]}
        raise SystemExit(f"{name}: id maxima are not the ones the patch was built for: {diff}")
    for t, (lo, hi) in meta["id_ranges"].items():
        n = tgt.query(f"SELECT count(*) FROM {t} WHERE id BETWEEN {lo} AND {hi}")[0][0]
        m = tgt.query(f"SELECT max(id) FROM {t}")[0][0]
        if n != meta["rows"][t] or m != hi:
            raise SystemExit(f"{name}: {t} has {n} rows in [{lo}, {hi}] (expected {meta['rows'][t]}), max id {m}")
    print(f"{name}: checked, {sum(meta['rows'].values())} new rows in {len(meta['rows'])} tables")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--src", required=True)
    b.add_argument("--dst", required=True)
    b.add_argument("--movie-id", required=True)
    b.add_argument("--out", required=True)
    a = sub.add_parser("apply")
    a.add_argument("--patch", required=True)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--duckdb")
    g.add_argument("--postgres")
    a.add_argument("--pg-container", default="pg_bench")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else apply(args)


if __name__ == "__main__":
    sys.exit(main())
