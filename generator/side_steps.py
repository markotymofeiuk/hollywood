"""Run steps that need only the bootstrap artifacts in a side workspace, early.

Step 50 (character bank) reads character_identity_bank.json, identity_bank.json
and modeling_priors.json; step 60 (title bank) reads title_grammar_bank.json,
temporal_regime_plan.json and modeling_priors.json. Neither reads anything
steps 10-40 produce, so with DATA_SYS_SIDE_STEPS=50,60 run_pipeline starts

    python side_steps.py run <base_dir> <run_pipeline args...>

at its start. That copies the workspace's code and bootstrap artifacts (*.py,
*.json) to <base_dir>/_side_steps/ and runs `run_pipeline.py --only <id>` there
for each listed step, with the same arguments (profile, seed, sizes) as the main
run. At SF10 step 50 takes ~7 h and step 60 ~45 min of CPU, while step 40 (LLM)
takes ~15 h, so both finish in its shadow.

When the main pipeline reaches one of those steps, adopt() waits for the side
run of that step, then copies its output file into the main workspace, and the
usual "outputs already present" check skips the step. If the side run failed or
died, nothing is copied and the main pipeline runs the step itself.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SIDE_DIRNAME = "_side_steps"
# step id -> output files (relative to the workspace) it produces
OUTPUTS = {
    50: ("entities/character_bank.csv",),
    60: ("entities/title_bank.csv",),
}
# run_pipeline options that select steps or reset state; the side run gets --only <id> instead
_SELECT_WITH_VALUE = {"--only", "--from-step", "--until-step"}
_SELECT_FLAGS = {"--force", "--fresh", "--resume-step100", "--reset-step100-resume", "--extend-step100"}


def requested() -> list[int]:
    raw = str(os.getenv("DATA_SYS_SIDE_STEPS", "") or "").strip()
    steps = []
    for part in raw.replace(" ", "").split(","):
        if part.isdigit() and int(part) in OUTPUTS:
            steps.append(int(part))
    return steps


def _marker(side: Path, sid: int) -> Path:
    return side / f"step{sid}.json"


def _forward_args(argv: list[str]) -> list[str]:
    out, skip, absolute_next = [], False, False
    for arg in argv:
        if skip:
            skip = False
            continue
        if absolute_next:
            absolute_next = False
            out.append(str(Path(arg).resolve()))
            continue
        name = arg.split("=", 1)[0]
        if name in _SELECT_WITH_VALUE:
            skip = "=" not in arg
            continue
        if name in _SELECT_FLAGS:
            continue
        if name == "--profile-file":
            if "=" in arg:
                arg = f"--profile-file={Path(arg.split('=', 1)[1]).resolve()}"
            else:
                absolute_next = True
        out.append(arg)
    return out


def spawn(base_dir: Path, steps: list[int], argv: list[str]) -> None:
    """Start the side runner unless every listed step is already done there or in the main workspace."""
    base_dir = Path(base_dir).resolve()
    side = base_dir / SIDE_DIRNAME
    todo = [
        sid for sid in steps
        if not all((base_dir / rel).exists() for rel in OUTPUTS[sid]) and not _side_ok(side, sid)
    ]
    if not todo:
        return
    side.mkdir(parents=True, exist_ok=True)
    with open(side / "run.lock", "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"  [side steps] runner already active in {side}", flush=True)
            return
    log = open(side / "runner.log", "a", encoding="utf-8")
    cmd = [sys.executable, str(Path(__file__).resolve()), "run", str(base_dir), ",".join(map(str, todo)), *_forward_args(argv)]
    env = dict(os.environ)
    env["DATA_SYS_SIDE_STEPS"] = ""  # set, so the profile's value does not re-enable it in the side run
    subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     start_new_session=True, cwd=str(base_dir), env=env)
    print(f"  [side steps] started steps {todo} in {side} (log {side / 'runner.log'})", flush=True)


def _side_ok(side: Path, sid: int) -> bool:
    marker = _marker(side, sid)
    if not marker.exists():
        return False
    try:
        info = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:
        return False
    return int(info.get("exit", 1)) == 0 and all((side / rel).exists() for rel in OUTPUTS[sid])


def run(base_dir: Path, steps: list[int], pipeline_args: list[str]) -> int:
    base_dir = Path(base_dir).resolve()
    side = base_dir / SIDE_DIRNAME
    side.mkdir(parents=True, exist_ok=True)
    with open(side / "run.lock", "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another side runner holds the lock; exiting", flush=True)
            return 0
        if not (side / "run_pipeline.py").exists():
            for src in sorted(base_dir.iterdir()):
                if src.is_file() and src.suffix in {".py", ".json"} and not src.name.startswith("."):
                    shutil.copy2(src, side / src.name)
        worst = 0
        for sid in steps:
            if _side_ok(side, sid):
                continue
            cmd = [sys.executable, "run_pipeline.py", *pipeline_args, "--only", str(sid)]
            started = time.time()
            print(f"[{time.strftime('%F %T')}] step {sid}: {' '.join(cmd)}", flush=True)
            with open(side / f"step{sid}.log", "a", encoding="utf-8") as out:
                code = subprocess.call(cmd, cwd=str(side), stdout=out, stderr=subprocess.STDOUT)
            if code == 0 and not all((side / rel).exists() for rel in OUTPUTS[sid]):
                code = 3
            _marker(side, sid).write_text(
                json.dumps({"exit": code, "seconds": round(time.time() - started), "args": cmd[2:]}), encoding="utf-8")
            print(f"[{time.strftime('%F %T')}] step {sid} exit {code} after {time.time() - started:.0f}s", flush=True)
            worst = worst or code
        return worst


def adopt(base_dir: Path, sid: int) -> bool:
    """Before step sid in the main pipeline: take the side run's output if it succeeded."""
    if sid not in OUTPUTS:
        return False
    base_dir = Path(base_dir).resolve()
    side = base_dir / SIDE_DIRNAME
    if not side.exists() or all((base_dir / rel).exists() for rel in OUTPUTS[sid]):
        return False
    waited = time.time()
    announced = False
    while not _marker(side, sid).exists():
        with open(side / "run.lock", "a", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if not announced:
                    print(f"  [side steps] waiting for step {sid} in {side} ...", flush=True)
                    announced = True
                time.sleep(15)
                continue
            fcntl.flock(lock, fcntl.LOCK_UN)
        if not _marker(side, sid).exists():
            print(f"  [side steps] side runner is not running and step {sid} has no result; running it here", flush=True)
            return False
    if not _side_ok(side, sid):
        print(f"  [side steps] step {sid} failed in the side run ({_marker(side, sid).read_text(encoding='utf-8').strip()}); running it here", flush=True)
        return False
    for rel in OUTPUTS[sid]:
        dst = base_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".side_tmp")
        shutil.copy2(side / rel, tmp)
        os.replace(tmp, dst)
    audit = side / "decision_logs" / "research_mode_audit.json"
    if audit.exists():
        (base_dir / "decision_logs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(audit, base_dir / "decision_logs" / f"side_step{sid}_research_mode_audit.json")
    info = json.loads(_marker(side, sid).read_text(encoding="utf-8"))
    print(f"  [side steps] step {sid}: adopted {', '.join(OUTPUTS[sid])} from {side} "
          f"(ran {info.get('seconds')}s there; waited {time.time() - waited:.0f}s)", flush=True)
    return True


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "run":
        sys.exit(run(Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(",") if x], sys.argv[4:]))
    print(__doc__)
    sys.exit(2)
