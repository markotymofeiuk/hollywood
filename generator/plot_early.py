"""Run step 110 (plot summaries) on the years step 100 has already committed.

A plot summary prompt only uses fields step 100 fixes when it assembles the movie
(generate_plot_summaries_api.build_movies_data: title, genre, year, tier, country,
language, tagline, director, actors, keywords). With DATA_SYS_PLOT_EARLY=1,
    python plot_early.py run <base_dir>
(started by step 100 after its setup, or by hand with the pipeline's environment)
watches step 100's committed years (_step100_resume/manifest.json and
shards/<table>/year=<Y>.arrow, the files step 100 merges into its final tables),
appends each new year's movie rows and flat rows (generate_movies.build_flat_table
on the year tables, with names from the latest checkpoint) to <base_dir>/_plot_early/
and runs generate_plot_summaries_api.py there with its share of the API limits
(DATA_SYS_PLOT_EARLY_RPM / _TPM per key). It waits for the early TV run first when
that is enabled. When step 100 is complete it summarises the last years and exits.

Before writing summaries, the real step 110 calls adopt(): it waits for the runner,
then takes an early summary only for movies whose prompt inputs equal those built
from step 100's final tables (anything step 100 changed after the year, e.g. the
post-loop critic, gets a fresh summary), and only if the early run recorded no
research fallback hits. Step 110 then writes the remaining summaries as usual and
its checks cover every summary, adopted or not.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

EARLY_DIRNAME = "_plot_early"
RESUME_DIRNAME = "_step100_resume"
YEAR_TABLES = ("movie", "cast_info", "movie_companies", "movie_keyword", "movie_directors")
POLL_SEC = 120
MAX_FAILED_FINAL_ROUNDS = 3


def enabled() -> bool:
    return str(os.getenv("DATA_SYS_PLOT_EARLY", "") or "").strip().lower() in {"1", "true", "yes", "on"}


def _log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def spawn(base_dir: Path) -> None:
    """Start the early runner in the background (from step 100, after its setup)."""
    base_dir = Path(base_dir)
    early = base_dir / EARLY_DIRNAME
    if (early / "DONE").exists():
        return
    early.mkdir(parents=True, exist_ok=True)
    log = open(early / "runner.log", "a", encoding="utf-8")
    subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "run", str(base_dir)],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
        cwd=str(base_dir),
    )
    print(f"  [Plot early] step 110 runner started on committed years in {early}", flush=True)


def _manifest(base_dir: Path) -> dict:
    try:
        return json.loads((base_dir / RESUME_DIRNAME / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _committed_years(base_dir: Path, manifest: dict) -> list[int]:
    last = manifest.get("last_completed_year")
    if last is None:
        return []
    shard_dir = base_dir / RESUME_DIRNAME / "shards" / "movie"
    years = []
    for path in shard_dir.glob("year=*.arrow"):
        try:
            year = int(path.stem.split("=", 1)[1])
        except ValueError:
            continue
        if year <= int(last):
            years.append(year)
    return sorted(years)


def _read_arrow_columns(path: Path, columns: list[str]):
    import pyarrow.ipc as ipc

    try:
        table = ipc.open_file(str(path)).read_all()
    except Exception:
        table = ipc.open_stream(str(path)).read_all()
    return table.select([c for c in columns if c in table.column_names]).to_pandas()


def _name_world(base_dir: Path) -> SimpleNamespace:
    """The name lookups generate_movies.build_flat_table reads from the world."""
    import pandas as pd

    # The latest committed world (it includes people step 100 added in earlier years).
    checkpoint = base_dir / RESUME_DIRNAME / "checkpoint" / "latest"
    if not (checkpoint / "persons.arrow").exists():
        checkpoint = base_dir / RESUME_DIRNAME / "checkpoint"
    persons = _read_arrow_columns(checkpoint / "persons.arrow", ["person_id", "name"])
    companies = _read_arrow_columns(checkpoint / "companies.arrow", ["company_id", "name"])
    keywords = pd.read_csv(base_dir / "entities" / "keyword.csv", low_memory=False)
    return SimpleNamespace(persons=persons, companies=companies, keywords=keywords, directors=persons)


def _write_frame(df, path: Path, table_name: str | None) -> None:
    from feather_sink import df_to_arrow

    tmp = path.with_name(path.name + ".tmp")
    df_to_arrow(df, str(tmp), table_name=table_name) if table_name else df_to_arrow(df, str(tmp))
    os.replace(tmp, path)


def _add_years(base_dir: Path, early: Path, years: list[int]) -> int:
    """Append the movie and flat rows of `years` to the early dir; returns rows added."""
    import pandas as pd
    from feather_sink import read_table
    from generate_movies import build_flat_table

    shards = base_dir / RESUME_DIRNAME / "shards"
    frames = {}
    for table in YEAR_TABLES:
        parts = []
        for year in years:
            path = shards / table / f"year={int(year)}.arrow"
            if path.exists():
                df = read_table(str(path), table)
                if not df.empty:
                    parts.append(df)
        frames[table] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    movies_new = frames["movie"]
    if movies_new.empty:
        return 0
    flat_new = build_flat_table(frames, _name_world(base_dir))
    movie_path, flat_path = early / "movie.arrow", early / "movies_flat.arrow"
    movies_old = read_table(str(movie_path), "movie") if movie_path.exists() else pd.DataFrame()
    flat_old = read_table(str(flat_path)) if flat_path.exists() else pd.DataFrame()
    if not movies_old.empty:
        known = set(movies_old["title_id"].astype(int))
        movies_new = movies_new[~movies_new["title_id"].astype(int).isin(known)]
        flat_new = flat_new[~flat_new["title_id"].astype(int).isin(known)]
    _write_frame(pd.concat([movies_old, movies_new], ignore_index=True), movie_path, "movie")
    _write_frame(pd.concat([flat_old, flat_new], ignore_index=True), flat_path, None)
    return len(movies_new)


def _summarise(base_dir: Path, early: Path) -> int:
    env = dict(os.environ)
    for name in ("RPM", "TPM"):
        share = env.get(f"DATA_SYS_PLOT_EARLY_{name}")
        if share:
            env[f"DATA_SYS_LLM_{name}"] = share
    env.pop("DATA_SYS_PLOT_EARLY", None)
    # Own research audit: the main one belongs to the running step.
    env["DATA_SYS_RESEARCH_AUDIT"] = str(early / "research_mode_audit.json")
    env["DATA_SYS_RESEARCH_AUDIT_LATEST"] = str(early / "research_mode_audit.json")
    env["DATA_SYS_STEP_ID"] = "110"
    env["DATA_SYS_STEP_NAME"] = "Generate Plot Summaries (early, during step 100)"
    # Each checkpoint rewrites the whole early movie table (arrow + csv): less often.
    env.setdefault("DATA_SYS_PLOT_SAVE_EVERY_SEC", "1800")
    cmd = [sys.executable, str(base_dir / "generate_plot_summaries_api.py"), "--base-dir", str(early), "--auto", *sys.argv[3:]]
    _log(f"running step 110 on {early} (RPM {env.get('DATA_SYS_LLM_RPM')}, TPM {env.get('DATA_SYS_LLM_TPM')} per key)")
    started = time.time()
    with open(early / "step110.log", "a", encoding="utf-8") as out:
        code = subprocess.call(cmd, env=env, cwd=str(base_dir), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    _log(f"step 110 round exit {code} after {time.time() - started:.0f}s")
    return code


def run(base_dir: Path) -> int:
    base_dir = Path(base_dir).resolve()
    early = base_dir / EARLY_DIRNAME
    early.mkdir(parents=True, exist_ok=True)
    with open(early / "run.lock", "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _log("another early plot runner holds the lock; exiting")
            return 0
        if (early / "DONE").exists():
            return 0
        state_path = early / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"years_added": [], "clean": False}
        tv_done = base_dir / "_tv_early" / "DONE"
        if str(os.getenv("DATA_SYS_TV_EARLY", "") or "").strip().lower() in {"1", "true", "yes", "on"} and not tv_done.exists():
            _log("waiting for the early TV run to finish (shares the API limits)")
            while not tv_done.exists() and not (base_dir / "STOP").exists() and _manifest(base_dir).get("status") != "complete":
                time.sleep(POLL_SEC)
        failed_final = 0
        while True:
            if (base_dir / "STOP").exists():
                _log("STOP file present; exiting")
                return 0
            manifest = _manifest(base_dir)
            complete = manifest.get("status") == "complete"
            new_years = [y for y in _committed_years(base_dir, manifest) if y not in state["years_added"]]
            if new_years:
                added = _add_years(base_dir, early, new_years)
                state["years_added"] = sorted(set(state["years_added"]) | set(new_years))
                state["clean"] = False
                state_path.write_text(json.dumps(state), encoding="utf-8")
                _log(f"added years {new_years[0]}-{new_years[-1]} ({added:,} movies)")
            if not state["clean"] and state["years_added"]:
                code = _summarise(base_dir, early)
                if code == 0:
                    state["clean"] = True
                    state_path.write_text(json.dumps(state), encoding="utf-8")
                else:
                    if complete:
                        failed_final += 1
                    time.sleep(POLL_SEC)  # back off, then retry the movies still missing
            if complete and not [y for y in _committed_years(base_dir, _manifest(base_dir)) if y not in state["years_added"]]:
                if state["clean"] or failed_final >= MAX_FAILED_FINAL_ROUNDS:
                    (early / "DONE").write_text(json.dumps({"clean": state["clean"], "years": len(state["years_added"])}), encoding="utf-8")
                    _log(f"step 100 complete; early summaries {'complete' if state['clean'] else 'partial'}; exiting")
                    return 0
                continue
            if state["clean"]:
                time.sleep(POLL_SEC)


def _input_key(m: dict) -> tuple:
    return tuple((key, str(m.get(key))) for key in sorted(m) if key != "title_id")


def adopt(base_dir: Path, movies_df, movies_data: list[dict]) -> int:
    """Before step 110 writes summaries: fill movies_df["plot_summary"] (where empty)
    with early summaries whose prompt inputs equal the final ones. Returns the count."""
    import pandas as pd
    from feather_sink import read_table
    from generate_plot_summaries_api import _is_acceptable_summary, _normalise_summary_text, build_movies_data

    base_dir = Path(base_dir).resolve()
    early = base_dir / EARLY_DIRNAME
    if not (early / "movie.arrow").exists():
        print("  [Plot early] no early summaries", flush=True)
        return 0
    print(f"  [Plot early] waiting for the early step-110 runner in {early} ...", flush=True)
    with open(early / "run.lock", "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # the runner holds it until it exits
    audit_path = early / "research_mode_audit.json"
    if audit_path.exists():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception:
            audit = None
        hits = 0
        if isinstance(audit, dict):
            hits = max(
                len([h for bucket in (audit.get("steps") or {}).values() if isinstance(bucket, dict) for h in (bucket.get("fallback_hits") or [])]),
                int(audit.get("fallback_hit_count", 0) or 0),
            )
        if not isinstance(audit, dict) or hits:
            print(f"  [Plot early] NOT used (early research audit {'unreadable' if not isinstance(audit, dict) else f'has {hits} fallback hits'})", flush=True)
            return 0
    early_movies = read_table(str(early / "movie"), "movie")
    flat_path = early / "movies_flat.arrow"
    early_flat = read_table(str(flat_path)) if flat_path.exists() else None
    if early_movies.empty or "plot_summary" not in early_movies.columns:
        print("  [Plot early] early movie table has no summaries", flush=True)
        return 0
    early_keys = {int(m["title_id"]): _input_key(m) for m in build_movies_data(early_movies, early_flat)}
    early_text = {
        int(tid): _normalise_summary_text(text)
        for tid, text in zip(early_movies["title_id"], early_movies["plot_summary"])
        if pd.notna(text) and str(text).strip()
    }
    if "plot_summary" not in movies_df.columns:
        movies_df["plot_summary"] = ""
    current = movies_df["plot_summary"].tolist()
    genres = movies_df["genre"].tolist()
    adopted = changed = missing = kept = 0
    for i, m in enumerate(movies_data):
        tid = int(m["title_id"])
        cur = current[i]
        if pd.notna(cur) and str(cur).strip() and _is_acceptable_summary(_normalise_summary_text(cur), genre=str(genres[i] or "")):
            kept += 1
            continue
        text = early_text.get(tid)
        if text is None:
            missing += 1
            continue
        if early_keys.get(tid) != _input_key(m):
            changed += 1
            continue
        current[i] = text
        adopted += 1
    movies_df["plot_summary"] = current
    print(
        f"  [Plot early] adopted {adopted:,} early summaries; {changed:,} movies changed after their year "
        f"(rewritten), {missing:,} without an early summary, {kept:,} already had one",
        flush=True,
    )
    return adopted


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(run(Path(sys.argv[2])))
    print(__doc__)
    sys.exit(2)
