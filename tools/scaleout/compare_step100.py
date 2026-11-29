#!/usr/bin/env python3
"""Acceptance test for parallel step 100: is a parallel run as close to the
serial run as two serial runs with different seeds are to each other?

    compare_step100.py --reference serial_s1 --seed-pair serial_s2 --candidate parallel_s1 [--candidate ...]

Each argument is a workspace whose step-100 tables (movie, cast_info,
movie_companies, movie_keyword, movie_directors, movie_crew, movie_links ...)
sit at its top level as .arrow files. For every statistic the report gives
the reference-vs-seed-pair distance (seed-to-seed variation) and each
candidate's distance to the reference; a candidate passes a statistic when
its distance is at most `--tolerance` x the seed-to-seed distance (plus a
small absolute floor for statistics that are identical across seeds).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.ipc as ipc


def read_arrow(ws: Path, name: str) -> pd.DataFrame | None:
    path = ws / f"{name}.arrow"
    if not path.exists():
        return None
    with open(path, "rb") as handle:
        try:
            reader = ipc.open_file(handle)
        except Exception:
            handle.seek(0)
            reader = ipc.open_stream(handle)
        return reader.read_all().to_pandas()


def distribution_stats(ws: Path) -> dict[str, np.ndarray]:
    """Per-entity samples whose distributions are compared."""
    out: dict[str, np.ndarray] = {}
    movie = read_arrow(ws, "movie")
    cast = read_arrow(ws, "cast_info")
    directors = read_arrow(ws, "movie_directors")
    companies = read_arrow(ws, "movie_companies")
    keywords = read_arrow(ws, "movie_keyword")
    crew = read_arrow(ws, "movie_crew")
    n_movies = len(movie) if movie is not None else 0
    if cast is not None and len(cast):
        per_person = cast.groupby("person_id")["title_id"].nunique()
        out["films_per_actor"] = per_person.to_numpy(dtype=float)
        out["cast_size"] = cast.groupby("title_id")["person_id"].size().to_numpy(dtype=float)
        # co-star degree and repeat pairs (top-billed 8 per movie to bound the pair count)
        top = cast[cast["billing_order"] <= 8][["title_id", "person_id"]]
        pairs = top.merge(top, on="title_id")
        pairs = pairs[pairs["person_id_x"] < pairs["person_id_y"]]
        pair_counts = pairs.groupby(["person_id_x", "person_id_y"]).size()
        out["costar_pair_repeats"] = pair_counts.to_numpy(dtype=float)
        deg = pd.concat([pairs["person_id_x"], pairs["person_id_y"]]).value_counts()
        out["costar_degree"] = deg.to_numpy(dtype=float)
        if movie is not None and "year" in movie.columns:
            years = movie.set_index("title_id")["year"]
            cy = cast[["person_id", "title_id"]].copy()
            cy["year"] = cy["title_id"].map(years)
            out["films_per_actor_year"] = cy.groupby(["person_id", "year"]).size().to_numpy(dtype=float)
    if directors is not None and len(directors):
        out["films_per_director"] = directors.groupby("director_id")["title_id"].nunique().to_numpy(dtype=float)
        if cast is not None and len(cast):
            da = directors.merge(cast[["title_id", "person_id"]], on="title_id")
            out["director_actor_repeats"] = da.groupby(["director_id", "person_id"]).size().to_numpy(dtype=float)
    if companies is not None and len(companies):
        out["films_per_company"] = companies.groupby("company_id")["title_id"].nunique().to_numpy(dtype=float)
    if keywords is not None and len(keywords):
        out["films_per_keyword"] = keywords.groupby("keyword_id")["title_id"].nunique().to_numpy(dtype=float)
        out["keywords_per_movie"] = keywords.groupby("title_id").size().to_numpy(dtype=float)
    if crew is not None and len(crew):
        out["films_per_crew"] = crew.groupby("person_id")["title_id"].nunique().to_numpy(dtype=float)
    if movie is not None and len(movie):
        for col in ("budget_usd", "box_office_usd", "rating", "num_votes", "runtime_minutes"):
            if col in movie.columns:
                out[f"movie_{col}"] = pd.to_numeric(movie[col], errors="coerce").dropna().to_numpy(dtype=float)
    out["_n_movies"] = np.array([n_movies], dtype=float)
    return out


def scalar_stats(ws: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    movie = read_arrow(ws, "movie")
    n = len(movie) if movie is not None else 0
    for path in sorted(ws.glob("*.arrow")):
        name = path.stem
        df = read_arrow(ws, name)
        if df is None or n == 0:
            continue
        out[f"rows_per_movie:{name}"] = len(df) / n
    if movie is not None and n:
        out["duplicate_titles"] = float(movie["title"].duplicated().sum())
    cast = read_arrow(ws, "cast_info")
    if cast is not None and len(cast) and "character_name" in cast.columns:
        names = cast["character_name"].fillna("")
        out["duplicate_character_names_share"] = float(names.duplicated().mean())
        out["distinct_actors"] = float(cast["person_id"].nunique())
    return out


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (as scipy.stats.ks_2samp)."""
    a, b = np.sort(a), np.sort(b)
    x = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, x, side="right") / a.size - np.searchsorted(b, x, side="right") / b.size)))


def _wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """1-D Wasserstein distance (as scipy.stats.wasserstein_distance)."""
    a, b = np.sort(a), np.sort(b)
    x = np.sort(np.concatenate([a, b]))
    dx = np.diff(x)
    fa = np.searchsorted(a, x[:-1], side="right") / a.size
    fb = np.searchsorted(b, x[:-1], side="right") / b.size
    return float(np.sum(np.abs(fa - fb) * dx))


def distance(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    if a.size == 0 or b.size == 0:
        return {"ks": float("nan"), "wasserstein_rel": float("nan"), "mean_rel": float("nan"), "p99_rel": float("nan"), "max_rel": float("nan")}
    scale = max(1e-12, float(np.mean(np.abs(a))))
    return {
        "ks": _ks(a, b),
        "wasserstein_rel": _wasserstein(a, b) / scale,
        "mean_rel": float(abs(np.mean(a) - np.mean(b)) / scale),
        "p99_rel": float(abs(np.percentile(a, 99) - np.percentile(b, 99)) / max(1e-12, abs(np.percentile(a, 99)))),
        "max_rel": float(abs(np.max(a) - np.max(b)) / max(1e-12, abs(np.max(a)))),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--seed-pair", required=True)
    ap.add_argument("--candidate", action="append", required=True)
    ap.add_argument("--tolerance", type=float, default=1.5)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    ref, pair = Path(args.reference), Path(args.seed_pair)
    cands = [Path(c) for c in args.candidate]
    d_ref, d_pair = distribution_stats(ref), distribution_stats(pair)
    d_cands = [distribution_stats(c) for c in cands]
    s_ref, s_pair = scalar_stats(ref), scalar_stats(pair)
    s_cands = [scalar_stats(c) for c in cands]
    report: dict[str, Any] = {"distributions": {}, "scalars": {}}
    fails = {str(c): [] for c in cands}
    print(f"{'statistic':28s} {'metric':16s} {'seed-to-seed':>12s} " + " ".join(f"{c.name[:14]:>14s}" for c in cands))
    for key in sorted(k for k in d_ref if not k.startswith("_")):
        if key not in d_pair:
            continue
        base = distance(d_ref[key], d_pair[key])
        cand_d = [distance(d_ref[key], dc[key]) if key in dc else None for dc in d_cands]
        report["distributions"][key] = {"seed_to_seed": base, "candidates": {str(c): d for c, d in zip(cands, cand_d)}}
        for metric in ("ks", "wasserstein_rel", "p99_rel", "max_rel"):
            row = f"{key:28s} {metric:16s} {base[metric]:12.4f} "
            for c, d in zip(cands, cand_d):
                v = float("nan") if d is None else d[metric]
                bad = not (v <= args.tolerance * base[metric] + 0.01)
                if bad and metric in ("ks", "wasserstein_rel"):
                    fails[str(c)].append(f"{key}.{metric}")
                row += f"{v:13.4f}{'*' if bad else ' '}"
            print(row)
    print()
    for key in sorted(s_ref):
        base = abs(s_ref[key] - s_pair.get(key, float("nan")))
        vals = [abs(s_ref[key] - sc.get(key, float("nan"))) for sc in s_cands]
        report["scalars"][key] = {"reference": s_ref[key], "seed_pair": s_pair.get(key), "candidates": {str(c): sc.get(key) for c, sc in zip(cands, s_cands)}}
        print(f"{key:44s} ref {s_ref[key]:12.4f}  seed {s_pair.get(key, float('nan')):12.4f}  " + "  ".join(f"{sc.get(key, float('nan')):12.4f}" for sc in s_cands))
    print()
    for c in cands:
        print(f"{c}: {'PASS' if not fails[str(c)] else 'outside tolerance: ' + ', '.join(fails[str(c)])}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"report": report, "fails": fails}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
