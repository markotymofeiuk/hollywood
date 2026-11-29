#!/usr/bin/env python3
"""Name-shape statistics of step-10 persons, from a persons.json or by generating them.

    name_shape.py --persons entities/persons.json
    name_shape.py --bank identity_bank.json --n 5148000 [--seed 42]

The second form runs step 10's generate_persons with the given identity bank
(other bootstrap artifacts from generator/) and reports the same statistics,
so a bank can be sized until SF10's names look like SF1's.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

GEN = Path(__file__).resolve().parents[2] / "generator"
SUFFIX = re.compile(r"\b(Jr\.|Sr\.|II|III|IV)$")
INITIAL = re.compile(r"\b[A-Z]\.\s")


def stats(names: list[str]) -> dict:
    n = len(names)
    tokens = collections.Counter(min(len(x.split()), 6) for x in names)
    first = collections.Counter(x.split()[0] for x in names if x.split())
    return {
        "n": n,
        "tokens": {k: round(v / n, 4) for k, v in sorted(tokens.items())},
        "suffix": round(sum(1 for x in names if SUFFIX.search(x)) / n, 4),
        "initial": round(sum(1 for x in names if INITIAL.search(x)) / n, 4),
        "hyphen": round(sum(1 for x in names if "-" in x) / n, 4),
        "five_plus": round(sum(v for k, v in tokens.items() if k >= 5) / n, 4),
        "distinct_first": len(first),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--persons")
    parser.add_argument("--bank")
    parser.add_argument("--n", type=int, default=5148000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if args.persons:
        data = json.loads(Path(args.persons).read_text(encoding="utf-8"))
        names = [p.get("name", "") for p in (data if isinstance(data, list) else data.values())]
    else:
        sys.path.insert(0, str(GEN))
        from generate_persons_procedural import generate_persons  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            for f in GEN.glob("*.json"):
                shutil.copy(f, tmp)
            shutil.copy(args.bank, Path(tmp) / "identity_bank.json")
            names = [p["name"] for p in generate_persons(args.n, seed=args.seed, base_dir=Path(tmp), mode="research")]
    print(json.dumps({"label": args.label or args.persons or args.bank, **stats(names)}))


if __name__ == "__main__":
    main()
