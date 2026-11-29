"""Run step 120 (TV summaries) while step 100 is still assembling movies.

Step 120 only reads tables that step 100 fixes during its setup, before the
year loop: tv_series, seasons, episodes and episode_cast (saved to
_step100_resume/globals/ and exported unchanged at the end), plus person names
(persons_enriched, from step 40). So with DATA_SYS_TV_EARLY=1, step 100 starts

    python tv_early.py run <base_dir>

after its setup. That copies those inputs to <base_dir>/_tv_early/ and runs
generate_tv_summaries.py there with a share of the API rate limits
(DATA_SYS_TV_EARLY_RPM / DATA_SYS_TV_EARLY_TPM per key), while step 100 uses
the rest. When the real step 120 starts, adopt() checks that step 100's final
TV tables and the name source equal those inputs; only then it copies the
summaries in, and step 120 (which skips series and episodes that already have
a summary) fills whatever is left. If anything differs, the early results are
set aside and step 120 runs as usual.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TV_TABLES = ("tv_series", "seasons", "episodes", "episode_cast")
OUTPUTS = ("tv_series.arrow", "tv_series.csv", "episodes.arrow", "episodes.csv")
EARLY_DIRNAME = "_tv_early"


def enabled() -> bool:
    return str(os.getenv("DATA_SYS_TV_EARLY", "") or "").strip().lower() in {"1", "true", "yes", "on"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_arrow(path: Path):
    import pyarrow.ipc as ipc

    try:
        return ipc.open_file(str(path)).read_all()
    except Exception:
        return ipc.open_stream(str(path)).read_all()


def _name_source(base_dir: Path) -> Path | None:
    """The file step 120 takes person names from (load_data: person, else persons_enriched)."""
    for name in ("person.arrow", "person.csv", "persons_enriched.arrow", "persons_enriched.csv"):
        if (base_dir / name).exists():
            return base_dir / name
    return None


def _name_map(path: Path, person_ids: set[int]) -> dict[int, str]:
    import pandas as pd

    if path.suffix == ".arrow":
        df = _read_arrow(path).to_pandas()
    else:
        df = pd.read_csv(path, low_memory=False)
    df = df[df["person_id"].astype(int).isin(person_ids)]
    return {int(pid): str(name) for pid, name in zip(df["person_id"], df["name"])}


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
    print(f"  [TV early] step 120 started on the setup TV tables in {early}", flush=True)


def run(base_dir: Path) -> int:
    base_dir = Path(base_dir).resolve()
    early = base_dir / EARLY_DIRNAME
    early.mkdir(parents=True, exist_ok=True)
    with open(early / "run.lock", "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another early TV runner holds the lock; exiting", flush=True)
            return 0
        if (early / "DONE").exists():
            return 0
        globals_dir = base_dir / "_step100_resume" / "globals"
        inputs = early / "inputs"
        if not (inputs / "manifest.json").exists():
            missing = [t for t in TV_TABLES if not (globals_dir / f"{t}.arrow").exists()]
            if missing:
                print(f"setup TV tables missing: {missing}", flush=True)
                return 1
            names = _name_source(base_dir)
            if names is None:
                print("no person name source", flush=True)
                return 1
            inputs.mkdir(parents=True, exist_ok=True)
            meta = {"tables": {}, "names": names.name}
            for table in TV_TABLES:
                shutil.copy2(globals_dir / f"{table}.arrow", inputs / f"{table}.arrow")
                shutil.copy2(globals_dir / f"{table}.arrow", early / f"{table}.arrow")
                meta["tables"][table] = _sha256(inputs / f"{table}.arrow")
            shutil.copy2(names, inputs / names.name)
            shutil.copy2(names, early / names.name)
            meta["names_sha256"] = _sha256(inputs / names.name)
            (inputs / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        env = dict(os.environ)
        for name in ("RPM", "TPM"):
            share = env.get(f"DATA_SYS_TV_EARLY_{name}")
            if share:
                env[f"DATA_SYS_LLM_{name}"] = share
        env.pop("DATA_SYS_TV_EARLY", None)
        # Own research audit: the main one is a JSON file step 100 rewrites without locking.
        env["DATA_SYS_RESEARCH_AUDIT"] = str(early / "research_mode_audit.json")
        env["DATA_SYS_RESEARCH_AUDIT_LATEST"] = str(early / "research_mode_audit.json")
        # Calls go to the run's usage log (inherited DATA_SYS_LLM_USAGE_LOG), filed under step 120.
        env["DATA_SYS_STEP_ID"] = "120"
        env["DATA_SYS_STEP_NAME"] = "Generate TV Summaries (early, during step 100)"
        cmd = [sys.executable, str(base_dir / "generate_tv_summaries.py"), "--base-dir", str(early), *sys.argv[3:]]
        started = time.time()
        print(f"running: {' '.join(cmd)} (RPM {env.get('DATA_SYS_LLM_RPM')}, TPM {env.get('DATA_SYS_LLM_TPM')} per key)", flush=True)
        code = subprocess.call(cmd, env=env, cwd=str(base_dir))
        print(f"step 120 on early inputs exit {code} after {time.time() - started:.0f}s", flush=True)
        if code == 0:
            (early / "DONE").write_text(json.dumps({"exit": code, "seconds": round(time.time() - started)}), encoding="utf-8")
        return code


def adopt(base_dir: Path) -> bool:
    """Before step 120: take the early summaries if their inputs equal step 100's final tables."""
    base_dir = Path(base_dir).resolve()
    early = base_dir / EARLY_DIRNAME
    meta_path = early / "inputs" / "manifest.json"
    if not meta_path.exists():
        return False
    print(f"  [TV early] waiting for the early step-120 run in {early} ...", flush=True)
    with open(early / "run.lock", "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # the runner holds it until it exits
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    problems = []
    for table in TV_TABLES:
        final = base_dir / f"{table}.arrow"
        if not final.exists():
            problems.append(f"{table}: no final table")
            continue
        if _sha256(final) == meta["tables"][table]:
            continue
        if not _read_arrow(final).equals(_read_arrow(early / "inputs" / f"{table}.arrow")):
            problems.append(f"{table}: final table differs from the setup copy")
    names_now = _name_source(base_dir)
    if names_now is None:
        problems.append("no person name source")
    elif names_now.name != meta["names"] or _sha256(names_now) != meta["names_sha256"]:
        cast = _read_arrow(early / "inputs" / "episode_cast.arrow").column("person_id").to_pylist()
        ids = {int(x) for x in cast}
        if _name_map(names_now, ids) != _name_map(early / "inputs" / meta["names"], ids):
            problems.append(f"episode-cast names differ between {names_now.name} and {meta['names']}")
    audit_path = early / "research_mode_audit.json"
    if audit_path.exists():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception:
            audit = None
        if not isinstance(audit, dict):
            problems.append("early research audit unreadable")
        else:
            hits = [hit for bucket in (audit.get("steps") or {}).values() if isinstance(bucket, dict)
                    for hit in (bucket.get("fallback_hits") or [])]
            if hits or int(audit.get("fallback_hit_count", 0) or 0):
                problems.append(f"early run recorded {max(len(hits), int(audit.get('fallback_hit_count', 0) or 0))} fallback hits")
    if problems:
        rejected = base_dir / f"{EARLY_DIRNAME}.rejected"
        shutil.rmtree(rejected, ignore_errors=True)
        early.rename(rejected)
        print(f"  [TV early] NOT used ({'; '.join(problems)}); moved to {rejected}", flush=True)
        return False
    copied = []
    for name in OUTPUTS:
        if (early / name).exists():
            shutil.copy2(early / name, base_dir / name)
            copied.append(name)
    if audit_path.exists():
        (base_dir / "decision_logs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(audit_path, base_dir / "decision_logs" / "tv_early_research_mode_audit.json")
    state = "complete" if (early / "DONE").exists() else "partial"
    print(f"  [TV early] inputs match step 100's final TV tables; adopted {state} early summaries ({', '.join(copied)})", flush=True)
    return True


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(run(Path(sys.argv[2])))
    if len(sys.argv) >= 3 and sys.argv[1] == "adopt":
        sys.exit(0 if adopt(Path(sys.argv[2])) else 1)
    print(__doc__)
    sys.exit(2)
