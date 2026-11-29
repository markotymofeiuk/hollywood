#!/usr/bin/env python3
"""Merge title-grammar samples into the shipped grammar, for more unique titles.

    merge_title_grammars.py <out.json> <base.json> <sample.json>... [--scale F]

The shipped grammar (48 words per vocabulary list, 18 title templates per
genre) stops yielding new titles at about 2.37M; SF10 needs 2.79M (1.3 titles
per movie, as SF1 and the release use). Each sample is a fresh run of the
step-58 prompts (generate_bootstrap_artifacts_api.py --artifact
title_grammar_bank --force, SF10 targets), given as its file or its run
directory (then its accepted chunks are used). Vocabulary lists and title
templates are unioned in order (base first, duplicates dropped); tagline
templates are unioned when their placeholders need no new values and then
deduplicated across genres as the generator does; year style phases,
placeholder policy and render constraints stay from the base.

--scale F caps each merged vocabulary list and each genre's template list at
round(F x its base length), so the grammar's size can be tuned (the
title-shape check in the commit picks F).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

GEN = Path(__file__).resolve().parents[2] / "generator"
sys.path.insert(0, str(GEN))

import generate_bootstrap_artifacts_api as boot  # noqa: E402

VOCAB = ("adjectives", "nouns", "abstract_nouns", "locations", "celestial_words",
         "technology_words", "mythic_words", "action_words", "franchise_affixes")


def load_sample(path: Path) -> dict:
    """A finished title_grammar_bank.json, or a sample run's base dir.

    DeepSeek sometimes loops on one chunk until the token limit, which fails
    the whole run; the chunks it did finish are saved under
    _dev/bootstrap_artifacts/*_accepted.json after passing the generator's own
    chunk validators, so a run dir contributes those.
    """
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    finished = path / "title_grammar_bank.json"
    if finished.exists():
        return json.loads(finished.read_text(encoding="utf-8"))
    sample: dict = {"genre_templates": {}, "tagline_templates": {}}
    chunks = path / "_dev" / "bootstrap_artifacts"
    vocab = chunks / "title_grammar_bank__vocab_accepted.json"
    if vocab.exists():
        payload = json.loads(vocab.read_text(encoding="utf-8"))
        sample.update({k: payload[k] for k in VOCAB if k in payload})
    for f in sorted(chunks.glob("title_grammar_bank__genre_templates_*_accepted.json")):
        sample["genre_templates"].update(json.loads(f.read_text(encoding="utf-8")).get("genre_templates") or {})
    for f in sorted(chunks.glob("title_grammar_bank__tagline_templates_*_accepted.json")):
        sample["tagline_templates"].update(json.loads(f.read_text(encoding="utf-8")).get("tagline_templates") or {})
    return sample


def union(base_values: list, extra_lists: list[list], cap: int | None) -> list:
    out = [v for v in base_values if str(v).strip()]
    seen = {boot._template_key(v) for v in out}
    for values in extra_lists:
        for v in values or []:
            key = boot._template_key(v)
            if key and key not in seen:
                seen.add(key)
                out.append(" ".join(str(v).split()))
    return out[:cap] if cap is not None else out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("base")
    parser.add_argument("samples", nargs="+")
    parser.add_argument("--scale", type=float, default=None)
    args = parser.parse_args()

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    samples = [load_sample(Path(p)) for p in args.samples]
    merged = json.loads(json.dumps(base))

    def cap(n: int) -> int | None:
        return None if args.scale is None else max(n, round(n * args.scale))

    for key in VOCAB:
        merged[key] = union(base.get(key, []), [s.get(key, []) for s in samples], cap(len(base.get(key, []))))
    for genre, templates in base["genre_templates"].items():
        merged["genre_templates"][genre] = union(
            templates, [(s.get("genre_templates") or {}).get(genre, []) for s in samples], cap(len(templates)))

    allowed = {boot._normalize_title_placeholder_token(p) for p in base["allowed_tagline_placeholders"]}
    base_values = set((base.get("tagline_placeholder_values") or {}).keys())

    def usable(template: str) -> bool:
        for field in boot._title_template_placeholders(template):
            if field not in allowed:
                return False
            canonical = boot._TITLE_GRAMMAR_BASE_PLACEHOLDER_ALIASES.get(field, field)
            if canonical not in boot._TITLE_GRAMMAR_BASE_PLACEHOLDER_ALIASES.values() and field not in base_values:
                return False
        return True

    for genre, templates in base["tagline_templates"].items():
        extra = [[t for t in (s.get("tagline_templates") or {}).get(genre, []) if usable(t)] for s in samples]
        merged["tagline_templates"][genre] = union(templates, extra, cap(len(templates)))
    merged["tagline_templates"], _ = boot._dedupe_title_grammar_taglines(merged)
    boot._validate_title_grammar_bank(merged)

    sizes = {key: [len(base.get(key, [])), len(merged[key])] for key in VOCAB}
    sizes["genre_templates"] = [sum(map(len, base["genre_templates"].values())), sum(map(len, merged["genre_templates"].values()))]
    sizes["tagline_templates"] = [sum(map(len, base["tagline_templates"].values())), sum(map(len, merged["tagline_templates"].values()))]
    merged["meta"] = {
        **dict(base.get("meta", {})),
        "merged": {
            "base": Path(args.base).name,
            "samples": [str(Path(p).parent.name) + "/" + Path(p).name for p in args.samples],
            "scale": args.scale,
            "method": "ordered union of vocabulary lists, title templates and placeholder-compatible tagline templates; phases and placeholder policy from base",
            "sizes_base_merged": sizes,
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {sizes}")


if __name__ == "__main__":
    main()
