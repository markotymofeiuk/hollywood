#!/usr/bin/env python3
"""Title-shape statistics of a step-60 title bank, from its CSV or by generating it.

    title_shape.py --bank-csv entities/title_bank.csv
    title_shape.py --grammar title_grammar_bank.json --n 2790000 [--seed 42]

The second form runs step 60's topup in a scratch directory with the given
grammar (other bootstrap artifacts from generator/, years 2000-2050, research
mode, fast taglines as in the SF profiles) and reports the same statistics,
so a grammar can be sized until SF10's titles look like SF1's.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

GEN = Path(__file__).resolve().parents[2] / "generator"


def stats(titles: pd.Series) -> dict:
    s = titles.astype(str)
    words = s.str.split().str.len().clip(upper=7)
    return {
        "n": int(len(s)),
        "words": {int(k): round(float(v), 4) for k, v in words.value_counts(normalize=True).sort_index().items()},
        "colon": round(float(s.str.contains(":").mean()), 4),
        "the_start": round(float(s.str.startswith("The ").mean()), 4),
        "distinct_first_word": int(s.str.split().str[0].nunique()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bank-csv")
    parser.add_argument("--grammar")
    parser.add_argument("--n", type=int, default=2790000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if args.bank_csv:
        titles = pd.read_csv(args.bank_csv, usecols=["title"], low_memory=False)["title"]
    else:
        os.environ.setdefault("DATA_SYS_FAST_TITLE_TAGLINES", "1")
        sys.path.insert(0, str(GEN))
        import topup_title_bank  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            for f in GEN.glob("*.json"):
                shutil.copy(f, tmp)
            shutil.copy(args.grammar, Path(tmp) / "title_grammar_bank.json")
            (Path(tmp) / "entities").mkdir()
            topup_title_bank.topup(Path(tmp), args.n, args.seed, start_year=2000, end_year=2050, mode="research")
            titles = pd.read_csv(Path(tmp) / "entities" / "title_bank.csv", usecols=["title"], low_memory=False)["title"]
    print(json.dumps({"label": args.label or args.bank_csv or args.grammar, **stats(titles)}))


if __name__ == "__main__":
    main()
