#!/usr/bin/env python3
"""Merge identity-bank samples into the shipped bank, adding names only.

    merge_identity_banks.py <out.json> <base.json> <sample.json>... [--scale F]

For each family of the base bank, the name lists (first_m, first_f, first_nb,
surnames, connectors) are unioned in order with the same nationality's lists
from the samples (sample_identity_bank.py): base first, duplicates dropped
(case-insensitive). Everything else (families, weights, regions, market bias,
the name-form probabilities and the defaults) stays as in the base, so the
nationality mix and name-form rates are unchanged; only the number of distinct
names grows.

--scale F caps each merged list at round(F x its base length), so the bank's
size can be tuned (the step-10 shape check in the commit picks F).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

GEN = Path(__file__).resolve().parents[2] / "generator"
sys.path.insert(0, str(GEN))

from generate_bootstrap_artifacts_api import _validate_identity_bank  # noqa: E402

NAME_LISTS = ("first_m", "first_f", "first_nb", "surnames", "connectors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("base")
    parser.add_argument("samples", nargs="+")
    parser.add_argument("--scale", type=float, default=None)
    args = parser.parse_args()

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    samples = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.samples]
    merged = json.loads(json.dumps(base))
    sizes = {}
    for family in merged["families"]:
        nat = str(family["nationality"]).casefold()
        extra = [f for s in samples for f in s.get("families", []) if str(f.get("nationality", "")).casefold() == nat]
        row = {}
        for key in NAME_LISTS:
            values = [v for v in family.get(key, []) if str(v).strip()]
            seen = {str(v).strip().casefold() for v in values}
            for f in extra:
                for v in f.get(key, []) or []:
                    v = " ".join(str(v).split())
                    if v and v.casefold() not in seen:
                        seen.add(v.casefold())
                        values.append(v)
            base_len = len(family.get(key, []))
            if base_len == 0:
                values = []  # a family without connectors (de/van/bin) keeps none
            elif args.scale is not None:
                values = values[: max(base_len, round(base_len * args.scale))]
            family[key] = values
            row[key] = [base_len, len(values)]
        sizes[family["nationality"]] = row
    _validate_identity_bank(merged)
    merged["meta"] = {
        **dict(base.get("meta", {})),
        "merged": {
            "base": Path(args.base).name,
            "samples": [Path(p).name for p in args.samples],
            "scale": args.scale,
            "method": "per-nationality ordered union of name lists; families, weights and probabilities from base",
            "list_sizes_base_merged": sizes,
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tot = {k: [sum(r[k][0] for r in sizes.values()), sum(r[k][1] for r in sizes.values())] for k in NAME_LISTS}
    print(f"wrote {args.out}: list totals base -> merged {tot}")


if __name__ == "__main__":
    main()
