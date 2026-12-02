"""Support for parallel step 100 (M4): world-state auditing, capture and merge.

This module is inert unless one of its environment switches is set.

DATA_SYS_STEP100_STATE_AUDIT=1
    Fingerprint every WorldState attribute at the start and at the end of each
    year's movie loop and append the names (and types) of the attributes the
    movies changed to <base_dir>/decision_logs/step100_state_audit.jsonl. Used
    to build and check the registry of mutable state that parallel shards must
    hand back to the parent.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import random
import struct
import sys
import threading
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

# Attributes the audit does not fingerprint: the graph runtime (its mutations
# go through add_edge/update_edge/expire_edge and are tracked separately) and
# objects that are not data (providers, configuration, open handles).
AUDIT_SKIP = {
    "graph",
    "edge_graph",
    "affinity_index",
    "edge_weights",
    "_friend_adj_all",
    "_rival_adj_all",
    "workspace",
    "llm",
    "llm_provider",
    "provider",
}


def state_audit_enabled() -> bool:
    return str(os.getenv("DATA_SYS_STEP100_STATE_AUDIT", "") or "").strip().lower() in {"1", "true", "yes", "on"}


def _fingerprint(obj: Any) -> tuple:
    """Cheap content fingerprint; order-sensitive for dicts and lists."""
    try:
        if isinstance(obj, pd.DataFrame):
            try:
                h = int(pd.util.hash_pandas_object(obj, index=True).sum())
            except Exception:
                h = hashlib.blake2b(pickle.dumps(obj, protocol=5), digest_size=8).hexdigest()
            return ("df", obj.shape, tuple(map(str, obj.columns)), h)
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                return ("nd", obj.shape, "O", hashlib.blake2b(pickle.dumps(obj, protocol=5), digest_size=8).hexdigest())
            return ("nd", obj.shape, str(obj.dtype), hashlib.blake2b(np.ascontiguousarray(obj).tobytes(), digest_size=8).hexdigest())
        if isinstance(obj, (np.random.RandomState,)):
            state = obj.get_state()
            return ("rs", hashlib.blake2b(state[1].tobytes(), digest_size=8).hexdigest(), int(state[2]))
        return ("pk", type(obj).__name__, hashlib.blake2b(pickle.dumps(obj, protocol=5), digest_size=8).hexdigest())
    except Exception as exc:  # unpicklable: fall back to identity and length
        size = None
        try:
            size = len(obj)  # type: ignore[arg-type]
        except Exception:
            pass
        return ("id", type(obj).__name__, id(obj), size, type(exc).__name__)


def fingerprint_world(world: Any) -> dict[str, tuple]:
    out: dict[str, tuple] = {}
    for name, value in list(vars(world).items()):
        if name in AUDIT_SKIP or callable(value) and not isinstance(value, (dict, list, set)):
            continue
        out[name] = _fingerprint(value)
    return out


def _describe(value: Any) -> str:
    kind = type(value).__name__
    try:
        if isinstance(value, dict) and value:
            first = next(iter(value.values()))
            return f"{kind}[{type(next(iter(value))).__name__}->{type(first).__name__}] len={len(value)}"
        if isinstance(value, (list, set, tuple)) and value:
            return f"{kind}[{type(next(iter(value))).__name__}] len={len(value)}"
        if isinstance(value, (pd.DataFrame, np.ndarray)):
            return f"{kind} shape={value.shape}"
        if hasattr(value, "__len__"):
            return f"{kind} len={len(value)}"
    except Exception:
        pass
    return kind


class YearStateAudit:
    """Records which world attributes the movies of each year changed."""

    def __init__(self, base_dir: str):
        self.path = Path(base_dir) / "decision_logs" / "step100_state_audit.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._start: dict[str, tuple] | None = None
        self._year: int | None = None
        self._t0 = 0.0

    def year_started(self, world: Any, year: int) -> None:
        self._year = int(year)
        self._t0 = time.perf_counter()
        self._start = fingerprint_world(world)

    def year_finished(self, world: Any, *, movies: int) -> None:
        if self._start is None:
            return
        end = fingerprint_world(world)
        changed = sorted(name for name in end if self._start.get(name) != end[name])
        added = sorted(name for name in end if name not in self._start)
        removed = sorted(name for name in self._start if name not in end)
        row = {
            "year": self._year,
            "movies": int(movies),
            "changed": {name: _describe(getattr(world, name, None)) for name in changed},
            "added": added,
            "removed": removed,
            "unfingerprintable": sorted(name for name, fp in end.items() if fp[0] == "id"),
            "year_sec": round(time.perf_counter() - self._t0, 2),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        self._start = None


# ---------------------------------------------------------------------------
# Parallel step 100: registry of mutable world state touched by the movie loop
# ---------------------------------------------------------------------------
# Built from the state audit above (20K run, year 2000) and the checkpoint
# payload in step100_resume._runtime_state_payload. Every attribute a movie
# changes must be listed here, be a cache (CACHE_*), or be handled by the
# caller (graph calls, demand_pool, previous_movies_for_links, year_bucket,
# evo_stats, table rows). Strict mode (DATA_SYS_STEP100_STRICT=1) fails a year
# whose movies change anything else.

COUNTER_ATTRS = (
    "person_film_count",
    "director_film_count",
    "company_film_count",
    "person_award_wins",
    "_keyword_usage_counts",
    "_yearly_workload",
    "_yearly_friendship_spawns",
    "_used_tagline_counts",
    "_used_tagline_template_family_counts",
)
# dict -> list; value = trim limit used by the code that appends (None: append-only)
LIST_DICT_ATTRS = {
    "person_recent": None,
    "director_recent": None,
    "company_recent": None,
    "director_recent_outcomes": 32,
    "company_recent_outcomes": 32,
    "genre_recent_outcomes": 48,
}
SET_DICT_ATTRS = ("director_writer_history",)
SET_ATTRS = (
    "used_titles",
    "_used_char_names_global",
    "_chemistry_pairs",
    "_audited_modeling_prior_sections",
    "_financial_config_audited_keys",
    "_crew_fallback_warned",
)
# list; value = (trim_when_longer_than, keep_last) used by the appending code, or None
LIST_ATTRS = {
    "_used_tagline_history": None,
    "_used_tagline_recent_entries": (256, 128),
}
BOOL_ARRAY_ATTRS = ("_title_bank_used_mask",)
INT_ATTRS = ("keyword_rerank_budget_remaining", "rerank_budget_remaining")
RNG_ATTRS = ("rng", "py_rng")
# Derived views that mirror the counters above in place: stale in the parent
# after a merge, so they are dropped (rebuilt on next use).
CACHE_MIRROR_ATTRS = ("_director_view", "_company_view")
# Caches keyed by year (or (year, ...)): entries for the merged year are dropped.
CACHE_YEAR_KEYED_ATTRS = (
    "_selection_year_state_cache",
    "_cast_year_cache",
    "_crew_year_pool_cache",
    "_director_year_edge_cache",
    "_financial_regime_cache",
)
# Static caches (pure functions of data that the movie loop does not change).
CACHE_STATIC_ATTRS = (
    "_archetype_target_vectors_cache",
    "_career_archetype_bias_cache",
    "_character_name_bank_cache",
    "_collaboration_style_archetype_bias_cache",
    "_company_genre_cache",
    "_financial_artifact_section_cache",
    "_financial_config_cache",
    "_financial_float_map_cache",
    "_financial_priors_cache",
    "_financial_required_float_cache",
    "_general_archetypes_cache",
    "_genre_archetype_bias_cache",
    "_genre_archetype_candidates_cache",
    "_keyword_exact_topic_cache",
    "_keyword_id_by_text_cache",
    "_keyword_view",
    "_latent_avoid_genre_index_cache",
    "_pid_to_career_stage",
    "_pid_to_gender",
    "_slot_archetype_candidates_cache",
    "_tag_bit_map",
    "_unique_archetypes_cache",
    "modeling_priors_payload",
    "_company_by_tier_genre",
    "_research_title_grammar",
    "_year_cache",
)
FRANCHISE_ATTRS = ("franchises", "movie_franchise_map")
REGISTERED = set(COUNTER_ATTRS) | set(LIST_DICT_ATTRS) | set(SET_DICT_ATTRS) | set(SET_ATTRS) | set(LIST_ATTRS) \
    | set(BOOL_ARRAY_ATTRS) | set(INT_ATTRS) | set(RNG_ATTRS)
CACHES = set(CACHE_MIRROR_ATTRS) | set(CACHE_YEAR_KEYED_ATTRS) | set(CACHE_STATIC_ATTRS)

_MISSING = object()


def _env_flag(name: str) -> bool:
    return str(os.getenv(name, "") or "").strip().lower() in {"1", "true", "yes", "on"}


def step100_workers() -> int:
    try:
        return max(0, int(str(os.getenv("DATA_SYS_STEP100_WORKERS", "0") or "0").strip()))
    except ValueError:
        return 0


def step100_parallel_mode() -> str:
    """'shard' (default): franchise head serial, tail split over k processes.
    'exact': each year runs in one forked child; the merged result must be
    byte-identical to the serial run (tests the capture/merge machinery)."""
    mode = str(os.getenv("DATA_SYS_STEP100_PARALLEL_MODE", "shard") or "shard").strip().lower()
    return mode if mode in {"shard", "exact"} else "shard"


def _overlap_new_items(before: list, after: list) -> list | None:
    """Items appended to `before` to get `after`, allowing for trimming of the
    front; None if `after` is not before+new with a trimmed front."""
    nb, na = len(before), len(after)
    if na >= nb and after[:nb] == before:
        return after[nb:]
    for n_new in range(1, na + 1):
        kept = na - n_new
        if kept <= nb and after[:kept] == before[nb - kept:]:
            return after[kept:]
    return None


class StateCapture:
    """Child side: snapshot the registered state at fork time, then diff."""

    def __init__(self, world: Any, *, strict: bool = False):
        self.present = {name: hasattr(world, name) for name in REGISTERED | set(FRANCHISE_ATTRS)}
        self.counters: dict[str, dict] = {}
        for name in COUNTER_ATTRS:
            value = getattr(world, name, None)
            if isinstance(value, dict):
                self.counters[name] = dict(value)
        self.list_dicts: dict[str, dict] = {}
        for name, limit in LIST_DICT_ATTRS.items():
            value = getattr(world, name, None)
            if isinstance(value, dict):
                if limit is None:
                    self.list_dicts[name] = {key: len(items) for key, items in value.items()}
                else:
                    self.list_dicts[name] = {key: list(items) for key, items in value.items()}
        self.set_dicts: dict[str, dict] = {}
        for name in SET_DICT_ATTRS:
            value = getattr(world, name, None)
            if isinstance(value, dict):
                self.set_dicts[name] = {key: set(items) for key, items in value.items()}
        self.sets: dict[str, set] = {}
        for name in SET_ATTRS:
            value = getattr(world, name, None)
            if isinstance(value, set):
                self.sets[name] = set(value)
        self.lists: dict[str, list] = {}
        for name in LIST_ATTRS:
            value = getattr(world, name, None)
            if isinstance(value, list):
                self.lists[name] = list(value)
        self.bool_arrays: dict[str, np.ndarray] = {}
        for name in BOOL_ARRAY_ATTRS:
            value = getattr(world, name, None)
            if isinstance(value, np.ndarray):
                self.bool_arrays[name] = value.copy()
        self.ints = {name: getattr(world, name, None) for name in INT_ATTRS}
        self.franchises = pickle.dumps([dict(item) for item in list(getattr(world, "franchises", []) or [])], protocol=5)
        self.strict = strict
        self.strict_fp = (
            {name: fp for name, fp in fingerprint_world(world).items() if name not in REGISTERED and name not in CACHES and name not in FRANCHISE_ATTRS}
            if strict else None
        )
        self.attrs_at_fork = set(vars(world))

    def delta(self, world: Any, *, include_new_caches: bool) -> dict[str, Any]:
        out: dict[str, Any] = {"new": {}, "counters": {}, "list_dicts": {}, "set_dicts": {}, "sets": {}, "lists": {},
                               "bool_arrays": {}, "ints": {}, "caches": {}}
        for name in COUNTER_ATTRS:
            value = getattr(world, name, None)
            if not isinstance(value, dict):
                continue
            if name not in self.counters:
                out["new"][name] = value
                continue
            before = self.counters[name]
            changes = []
            for key, count in value.items():
                old = before.get(key, _MISSING)
                if old is _MISSING:
                    changes.append((key, count, True))
                elif count != old:
                    changes.append((key, count - old, False))
            removed = [key for key in before if key not in value]
            if changes or removed:
                out["counters"][name] = (changes, removed)
        for name, limit in LIST_DICT_ATTRS.items():
            value = getattr(world, name, None)
            if not isinstance(value, dict):
                continue
            if name not in self.list_dicts:
                out["new"][name] = value
                continue
            before = self.list_dicts[name]
            changes = []
            for key, items in value.items():
                old = before.get(key, _MISSING)
                if old is _MISSING:
                    changes.append((key, "new", list(items)))
                elif limit is None:
                    if len(items) != old:
                        changes.append((key, "append", list(items[old:])))
                elif items != old:
                    added = _overlap_new_items(old, list(items))
                    changes.append((key, "append", added) if added is not None else (key, "replace", list(items)))
            if changes:
                out["list_dicts"][name] = changes
        for name in SET_DICT_ATTRS:
            value = getattr(world, name, None)
            if not isinstance(value, dict):
                continue
            if name not in self.set_dicts:
                out["new"][name] = value
                continue
            before = self.set_dicts[name]
            changes = []
            for key, items in value.items():
                old = before.get(key)
                if old is None:
                    changes.append((key, set(items)))
                elif len(items) != len(old) or items != old:
                    changes.append((key, set(items) - old))
            if changes:
                out["set_dicts"][name] = changes
        for name in SET_ATTRS:
            value = getattr(world, name, None)
            if not isinstance(value, set):
                continue
            if name not in self.sets:
                out["new"][name] = value
                continue
            added = value - self.sets[name]
            if added:
                out["sets"][name] = added
        for name, trim in LIST_ATTRS.items():
            value = getattr(world, name, None)
            if not isinstance(value, list):
                continue
            if name not in self.lists:
                out["new"][name] = value
                continue
            before = self.lists[name]
            if value != before:
                added = _overlap_new_items(before, value)
                if added is not None and len(value) == len(before) + len(added):
                    out["lists"][name] = ("append", None, added)
                else:
                    # trimmed (possibly several times): the first shard replaces
                    # the list exactly; later shards append what they added
                    out["lists"][name] = ("trimmed", list(value), added)
        for name in BOOL_ARRAY_ATTRS:
            value = getattr(world, name, None)
            if not isinstance(value, np.ndarray):
                continue
            before = self.bool_arrays.get(name)
            if before is None or before.shape != value.shape:
                out["new"][name] = value
            else:
                idx = np.flatnonzero(value & ~before)
                if idx.size:
                    out["bool_arrays"][name] = idx
        for name in INT_ATTRS:
            value = getattr(world, name, None)
            old = self.ints.get(name)
            if isinstance(value, int) and isinstance(old, int) and value != old:
                out["ints"][name] = value - old
        out["franchises_changed"] = pickle.dumps(
            [dict(item) for item in list(getattr(world, "franchises", []) or [])], protocol=5
        ) != self.franchises
        if out["franchises_changed"]:
            out["franchises"] = [dict(item) for item in list(getattr(world, "franchises", []) or [])]
        if include_new_caches:
            for name in sorted(set(vars(world)) - self.attrs_at_fork):
                if name in CACHES:
                    out["caches"][name] = getattr(world, name)
        if self.strict_fp is not None:
            now = {name: fp for name, fp in fingerprint_world(world).items() if name not in REGISTERED and name not in CACHES and name not in FRANCHISE_ATTRS}
            changed = sorted(name for name in now if self.strict_fp.get(name) != now[name])
            if changed:
                raise RuntimeError(f"step 100 parallel strict mode: unregistered world state changed in a shard: {changed}")
        return out


def apply_delta(world: Any, delta: dict[str, Any], *, first: bool) -> None:
    """Parent side: merge one shard's delta (shards are merged in shard order)."""
    for name, value in delta["new"].items():
        current = getattr(world, name, None)
        if current is None:
            setattr(world, name, value)
        elif name in COUNTER_ATTRS:
            for key, count in value.items():
                current[key] = current.get(key, 0) + count
        elif name in LIST_DICT_ATTRS:
            limit = LIST_DICT_ATTRS[name]
            for key, items in value.items():
                bucket = current.setdefault(key, []) if not isinstance(current, defaultdict) else current[key]
                bucket.extend(items)
                if limit is not None and len(bucket) > limit:
                    del bucket[:-limit]
        elif name in SET_DICT_ATTRS:
            for key, items in value.items():
                current.setdefault(key, set()).update(items)
        elif name in SET_ATTRS:
            current.update(value)
        elif name in LIST_ATTRS:
            current.extend(value)
            _trim_list(current, LIST_ATTRS[name])
        elif name in BOOL_ARRAY_ATTRS:
            current |= value
    for name, (changes, removed) in delta["counters"].items():
        current = getattr(world, name)
        for key, amount, is_new in changes:
            if is_new and key not in current:
                current[key] = amount
            else:
                current[key] = current.get(key, 0) + amount
        for key in removed:
            current.pop(key, None)
    for name, changes in delta["list_dicts"].items():
        current = getattr(world, name)
        limit = LIST_DICT_ATTRS[name]
        for key, kind, items in changes:
            if kind == "replace" and first:
                current[key] = items if not isinstance(current, defaultdict) else _replace_list(current, key, items)
                continue
            bucket = current[key] if isinstance(current, defaultdict) else current.setdefault(key, [])
            bucket.extend(items)
            if limit is not None and len(bucket) > limit:
                del bucket[:-limit]
    for name, changes in delta["set_dicts"].items():
        current = getattr(world, name)
        for key, items in changes:
            current.setdefault(key, set()).update(items)
    for name, added in delta["sets"].items():
        getattr(world, name).update(added)
    for name, (kind, full, added) in delta["lists"].items():
        current = getattr(world, name)
        if kind == "trimmed" and first:
            current[:] = full
        else:
            current.extend(added if added is not None else full)
            _trim_list(current, LIST_ATTRS[name])
    for name, idx in delta["bool_arrays"].items():
        getattr(world, name)[idx] = True
    for name, amount in delta["ints"].items():
        setattr(world, name, int(getattr(world, name, 0) or 0) + int(amount))
    if delta.get("franchises_changed"):
        current = list(getattr(world, "franchises", []) or [])
        incoming = delta.get("franchises") or []
        if len(current) != len(incoming):
            raise RuntimeError("step 100 parallel: franchise list length changed in a shard")
        for mine, theirs in zip(current, incoming):
            mine.clear()
            mine.update(theirs)
    for name, value in delta["caches"].items():
        if not hasattr(world, name):
            setattr(world, name, value)


def _replace_list(container: dict, key: Any, items: list) -> list:
    container[key] = items
    return items


def _trim_list(items: list, rule: Any) -> None:
    if rule is None:
        return
    longer_than, keep_last = rule
    if len(items) > longer_than:
        del items[:-keep_last]


def invalidate_after_merge(world: Any, year: int) -> None:
    """Drop derived views that mirror merged counters (rebuilt on next use)."""
    for name in CACHE_MIRROR_ATTRS:
        if getattr(world, name, None) is not None:
            setattr(world, name, None)
    view = getattr(world, "_keyword_view", None)
    if isinstance(view, dict) and "usage_src" in view:
        view["usage_src"] = None
    for name in CACHE_YEAR_KEYED_ATTRS:
        cache = getattr(world, name, None)
        if not isinstance(cache, dict):
            continue
        for key in list(cache.keys()):
            try:
                key_year = int(key[0] if isinstance(key, tuple) else key)
            except Exception:
                continue
            if key_year == int(year):
                cache.pop(key, None)


# ---------------------------------------------------------------------------
# Fork pool and child setup
# ---------------------------------------------------------------------------

def fork_map(tasks: Sequence[Callable[[], Any]]) -> list[Any]:
    """Run each task in its own forked child (copy-on-write view of the parent)
    and return the pickled results in task order. Any child failure raises."""
    from policy_runtime import flush_jsonl_handles

    sys.stdout.flush()
    sys.stderr.flush()
    flush_jsonl_handles()
    gc.collect()
    gc.freeze()  # keep the GC from touching (and so copying) every inherited object
    children: list[tuple[int, int]] = []
    try:
        for task in tasks:
            read_fd, write_fd = os.pipe()
            pid = os.fork()
            if pid == 0:  # child
                os.close(read_fd)
                code = 0
                try:
                    payload = pickle.dumps(("ok", task()), protocol=5)
                except BaseException:
                    payload = pickle.dumps(("error", traceback.format_exc()), protocol=5)
                    code = 1
                try:
                    with os.fdopen(write_fd, "wb") as handle:
                        handle.write(struct.pack("<Q", len(payload)))
                        handle.write(payload)
                    sys.stdout.flush()
                    sys.stderr.flush()
                finally:
                    os._exit(code)
            os.close(write_fd)
            children.append((pid, read_fd))
        results: list[Any] = []
        errors: list[str] = []
        for index, (pid, read_fd) in enumerate(children):
            with os.fdopen(read_fd, "rb") as handle:
                header = handle.read(8)
                data = handle.read() if len(header) == 8 else b""
            _, status = os.waitpid(pid, 0)
            if len(header) != 8 or len(data) != struct.unpack("<Q", header)[0]:
                errors.append(f"shard {index}: no result (exit status {status}; killed or out of memory?)")
                results.append(None)
                continue
            kind, value = pickle.loads(data)
            if kind != "ok":
                errors.append(f"shard {index} failed:\n{value}")
                results.append(None)
            else:
                results.append(value)
        if errors:
            raise RuntimeError("step 100 parallel year failed: " + "\n".join(errors))
        return results
    finally:
        for pid, _ in children:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
        gc.unfreeze()


class GraphCallRecorder:
    """Child side: record the graph mutations a shard makes (still applied
    locally so the shard sees its own edges) and keep them off the disk."""

    METHODS = ("add_edge", "update_edge", "expire_edge", "apply_edge_batch")

    def __init__(self, graph: Any):
        self.calls: list[tuple[str, tuple, dict]] = []
        self._depth = [0]
        self.graph = graph
        if graph is None:
            return
        try:
            import graph_runtime

            graph_runtime.DELTA_FLUSH_THRESHOLD = 1 << 62
            graph_runtime.CLOSURE_FLUSH_THRESHOLD = 1 << 62
            graph_runtime.EVENT_FLUSH_THRESHOLD = 1 << 62
        except Exception:
            pass
        for name in self.METHODS:
            original = getattr(graph, name, None)
            if original is None:
                continue
            setattr(graph, name, self._wrap(name, original))
        if hasattr(graph, "_write_live_manifest"):
            graph._write_live_manifest = lambda: None

    def _wrap(self, name: str, original: Callable[..., Any]) -> Callable[..., Any]:
        depth = self._depth

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Only top-level calls are recorded: a recorded method that calls
            # another one internally is replayed once, as a whole.
            if depth[0] == 0:
                self.calls.append((name, args, kwargs))
            depth[0] += 1
            try:
                return original(*args, **kwargs)
            finally:
                depth[0] -= 1
        return wrapper


def replay_graph_calls(graph: Any, calls: Sequence[tuple[str, tuple, dict]]) -> None:
    for name, args, kwargs in calls:
        getattr(graph, name)(*args, **kwargs)


def shard_seed(world_seed: Any, year: int, shard: int) -> int:
    digest = hashlib.blake2b(f"step100-shard|{world_seed}|{int(year)}|{int(shard)}".encode(), digest_size=4).hexdigest()
    return int(digest, 16)


def start_stack_sampler(path: str, *, interval: float = 0.01, flush_every: float = 60.0) -> Callable[[], None]:
    """Diagnostics only (DATA_SYS_STEP100_SAMPLE_PROFILE=<dir>): a daemon thread samples
    the calling thread's Python stack every `interval` seconds and rewrites `path` with
    inclusive and self sample counts per function every `flush_every` seconds. It only
    reads frames, so the program's results are unchanged. Returns a stop function."""
    target = threading.get_ident()
    inclusive: dict[str, int] = defaultdict(int)
    self_counts: dict[str, int] = defaultdict(int)
    lines: dict[str, int] = defaultdict(int)
    total = [0]
    stop = threading.Event()
    started = time.time()

    def write() -> None:
        def top(counts: dict[str, int], n: int) -> list[str]:
            return [f"{c:9d} {100.0 * c / max(1, total[0]):6.2f}%  {k}" for k, c in sorted(counts.items(), key=lambda kv: -kv[1])[:n]]
        out = [f"samples {total[0]} over {time.time() - started:.0f}s (interval {interval}s)", "", "INCLUSIVE"]
        out += top(inclusive, 80) + ["", "SELF"] + top(self_counts, 50) + ["", "SELF LINES"] + top(lines, 50)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write("\n".join(out) + "\n")
        os.replace(tmp, path)

    def run() -> None:
        last = time.time()
        while not stop.wait(interval):
            frame = sys._current_frames().get(target)
            if frame is None:
                continue
            total[0] += 1
            seen = set()
            first = True
            while frame is not None:
                code = frame.f_code
                key = f"{code.co_filename.rsplit('/', 1)[-1]}:{code.co_name}"
                if first:
                    self_counts[key] += 1
                    lines[f"{key}:{frame.f_lineno}"] += 1
                    first = False
                if key not in seen:
                    inclusive[key] += 1
                    seen.add(key)
                frame = frame.f_back
            if time.time() - last >= flush_every:
                last = time.time()
                try:
                    write()
                except Exception:
                    pass

    thread = threading.Thread(target=run, name="stack-sampler", daemon=True)
    thread.start()

    def finish() -> None:
        stop.set()
        thread.join(timeout=5)
        try:
            write()
        except Exception:
            pass

    return finish


def child_setup(world: Any, *, shard: int, shards: int, year: int, reseed: bool, resume_manager: Any) -> GraphCallRecorder:
    """Prepare a freshly forked child to assemble its shard of a year."""
    import llm_provider
    from policy_runtime import start_jsonl_parts

    if reseed:
        seed = shard_seed(getattr(world, "seed", 0), year, shard)
        world.rng = np.random.RandomState(seed)
        world.py_rng = random.Random(seed)
    start_jsonl_parts(f".shard{int(shard):03d}.part")
    # Fresh LLM client (its HTTP connections belong to the parent) and an
    # equal share of the per-key rate limits.
    llm_provider._global_client = None
    for lock_name in ("_USAGE_LOG_LOCK", "_OUTPUT_ESTIMATES_LOCK"):
        if hasattr(llm_provider, lock_name):
            setattr(llm_provider, lock_name, threading.Lock())
    if shards > 1:
        for env_name in ("DATA_SYS_LLM_RPM", "DATA_SYS_LLM_TPM"):
            raw = os.getenv(env_name)
            try:
                value = float(raw) if raw not in (None, "") else 0.0
            except ValueError:
                value = 0.0
            if value > 0:
                os.environ[env_name] = str(value / shards)
    if resume_manager is not None:
        resume_manager.chunk_prefix = f"s{int(shard):03d}-"
    if reseed:  # unique-name banks: disjoint rows per shard, so no duplicates across shards
        global BANK_SHARD
        BANK_SHARD = (int(shard), int(shards))
    # DATA_SYS_STEP100_PARTITION=hash: each shard sees 1/k of the year's people
    # and companies (rejected at 20K: flattens casting); default "none": every
    # shard sees the full pools, within-year usage of other shards is unseen.
    partition = str(os.getenv("DATA_SYS_STEP100_PARTITION", "none") or "none").strip().lower()
    if reseed and partition == "hash":
        global SHARD
        SHARD = (int(shard), int(shards))
        invalidate_after_merge(world, year)  # views the parent built for the head used the full pools
    return GraphCallRecorder(getattr(world, "graph", None))


# ---------------------------------------------------------------------------
# Shard partition (shard mode only)
# ---------------------------------------------------------------------------
# A shard sees 1/k of the persons and companies of each year (hash of id and
# year), so the films-per-person load per shard matches the serial run's
# movies/people ratio instead of every shard drawing on the same stars.
SHARD: tuple[int, int] | None = None  # (shard index, shard count): person/company partition
BANK_SHARD: tuple[int, int] | None = None  # title-bank and character-name rows: always split in shard mode
SHARD_MIN_POOL = 8


def _mix64(values: np.ndarray, salt: int) -> np.ndarray:
    x = values.astype(np.uint64, copy=True)
    with np.errstate(over="ignore"):
        x += np.uint64((salt * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return x


def shard_keep_mask(ids: Any, year: int) -> np.ndarray | None:
    """Boolean mask of the ids this shard may use in `year` (None outside a shard)."""
    if SHARD is None:
        return None
    shard, shards = SHARD
    arr = np.asarray(ids, dtype=np.int64)
    return (_mix64(arr, int(year) * 1_000_003 + 17) % np.uint64(shards)) == np.uint64(shard)


def shard_filter(frame: Any, id_col: str, year: int) -> Any:
    """Rows of a candidate frame this shard may use; the full frame when not in
    a shard or when the shard's share would be too small to choose from."""
    if SHARD is None or frame is None or len(frame) == 0 or id_col not in getattr(frame, "columns", ()):
        return frame
    keep = shard_keep_mask(frame[id_col].to_numpy(), year)
    if keep is None or int(keep.sum()) < SHARD_MIN_POOL:
        return frame
    return frame[keep]


def shard_index_mask(indices: np.ndarray, salt: int) -> np.ndarray | None:
    """For bank rows (titles, character names): rows with index % k == shard."""
    if BANK_SHARD is None:
        return None
    shard, shards = BANK_SHARD
    return (_mix64(np.asarray(indices, dtype=np.int64), salt) % np.uint64(shards)) == np.uint64(shard)


# ---------------------------------------------------------------------------
# Shared within-year usage (shard mode, no partition)
# ---------------------------------------------------------------------------
# Without a partition every shard sees the full pools, but a star cast by one
# shard would look unused to the others until the merge. The parent therefore
# builds the year's usage arrays before forking and moves them to anonymous
# shared memory (inherited by the forked shards), so each shard's picks raise
# the film counts / recent-window / workload the other shards score with, as
# in the serial run. Concurrent += on one element can rarely lose an update.

def share_usage_enabled() -> bool:
    return str(os.getenv("DATA_SYS_STEP100_SHARE_USAGE", "1") or "1").strip().lower() in {"1", "true", "yes", "on"}


def _shared_copy(arr: np.ndarray) -> np.ndarray:
    import mmap

    src = np.ascontiguousarray(arr)
    buf = mmap.mmap(-1, max(1, src.nbytes))  # anonymous MAP_SHARED: shared with forked children
    out = np.frombuffer(buf, dtype=src.dtype, count=src.size).reshape(src.shape)
    out[...] = src
    return out


def share_year_usage(world: Any, year: int) -> list[str]:
    """In the parent, before forking a shard-mode year. Returns what was shared."""
    import assembly

    shared: list[str] = []
    selection = assembly._get_selection_year_state(world, int(year))
    try:
        assembly.warm_cast_text_decompositions(selection.actor_cache)
        shared.append("actors.text_decompositions")
    except Exception:
        pass
    for name in ("film_count", "recent_window", "yearly_workload", "unused_flags"):
        value = getattr(selection, name, None)
        if isinstance(value, np.ndarray):
            setattr(selection, name, _shared_copy(value))
            shared.append(f"actors.{name}")
    for label, builder in (("directors", assembly._director_year_view), ("companies", assembly._company_year_view)):
        try:
            view = builder(world, int(year))
        except Exception:
            continue
        for key in ("film_counts", "recent_window"):
            if isinstance(view.get(key), np.ndarray):
                view[key] = _shared_copy(view[key])
                shared.append(f"{label}.{key}")
    try:
        keyword_view = assembly._keyword_static_view(world)
        usage = assembly._keyword_usage_array(world, keyword_view)
        keyword_view["usage"] = _shared_copy(usage)
        shared.append("keywords.usage")
    except Exception:
        pass
    return shared


def shared_float_array(values: Sequence[float]) -> np.ndarray:
    """A float64 array in anonymous shared memory (visible to forked shards)."""
    return _shared_copy(np.asarray(list(values), dtype=float))


_BANK_SUBSET_CACHE: dict[tuple[int, int, int], tuple[Any, np.ndarray]] = {}


def shard_bank_subset(indices: Any, salt: int) -> Any:
    """Shard mode: this shard's rows of a title/character-name bank pool
    (index + salt) % k == shard, so shards never pick the same unique name.
    The subset of each pool array is computed once (pools are memoised
    arrays; one character pick per cast slot would otherwise rescan ~1.8M
    rows). Outside a shard the input is returned unchanged."""
    if BANK_SHARD is None:
        return indices
    shard, shards = BANK_SHARD
    key = (id(indices), int(getattr(indices, "size", len(indices))), int(salt))
    hit = _BANK_SUBSET_CACHE.get(key)
    if hit is not None and hit[0] is indices:
        return hit[1]
    arr = np.asarray(indices)
    subset = arr[(arr.astype(np.int64) + int(salt)) % int(shards) == int(shard)]
    if subset.size == 0:
        subset = arr
    if len(_BANK_SUBSET_CACHE) > 4096:
        _BANK_SUBSET_CACHE.clear()
    _BANK_SUBSET_CACHE[key] = (indices, subset)  # keeps the source alive, so its id stays unique
    return subset
