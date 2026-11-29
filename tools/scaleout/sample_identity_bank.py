#!/usr/bin/env python3
"""Draw one more sample of the step-8 identity-bank prompt for an existing bank.

    sample_identity_bank.py <out.json> [--base identity_bank.json] [--n-persons N ...]

The shipped bank (22 nationalities, ~24 first names per gender and ~30
surnames each) runs out of simple names long before SF10's 5.1M persons, so
the generator falls back to longer names (middle names, double surnames,
suffixes). More names per nationality fix that. This script runs the same
grouped prompt the pipeline uses (_prompt_identity_bank_group, with each
group's temperature and token limit), but with each group's allowed
nationalities set to the ones the base bank already has, so a sample adds
names to existing nationalities and none of its own. merge_identity_banks.py
unions the samples into the base.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

GEN = Path(__file__).resolve().parents[2] / "generator"
sys.path.insert(0, str(GEN))

import generate_bootstrap_artifacts_api as boot  # noqa: E402
from llm_provider import get_llm_client  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--base", default=str(GEN / "identity_bank.json"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--n-movies", type=int, default=2145000)
    parser.add_argument("--n-persons", type=int, default=5148000)
    parser.add_argument("--n-companies", type=int, default=193000)
    parser.add_argument("--n-keywords", type=int, default=234000)
    parser.add_argument("--n-titles", type=int, default=2790000)
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2050)
    args = parser.parse_args()

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    have = {str(f["nationality"]).casefold(): str(f["nationality"]) for f in base["families"]}
    client = get_llm_client()
    model = str(args.model or boot._artifact_specs()["identity_bank"]["default_model"])
    out_dir = Path(args.out).resolve().parent
    families: list[dict] = []
    for group in boot._IDENTITY_BANK_GROUPS:
        allowed = tuple(have[n.casefold()] for n in group["nationalities"] if n.casefold() in have)
        allowed = tuple(dict.fromkeys(allowed))
        if not allowed:
            continue
        payload = boot._generate_json_artifact(
            client=client,
            artifact_name=f"identity_bank__{group['name']}",
            prompt=boot._prompt_identity_bank_group(args, str(group["name"]), allowed, len(allowed)),
            model=model,
            temperature=float(group["temperature"]),
            max_tokens=int(group["max_tokens"]),
            thinking_budget=None,
            base_dir=out_dir,
            coerce=boot._coerce_identity_bank_group_payload,
            validate=lambda row, _m=len(allowed): boot._validate_identity_bank_family_rows(row.get("families"), minimum=_m),
            timeout_sec=150.0,
            max_attempts=4,
        )
        got = [f for f in payload.get("families", []) if isinstance(f, dict)]
        families += got
        print(f"{group['name']}: asked {len(allowed)} ({', '.join(allowed)}), got {[f.get('nationality') for f in got]}", flush=True)
    out = {
        "families": families,
        # The model the provider actually sent (DATA_SYS_LLM_PIN_MODEL=1 replaces the step's default name).
        "meta": {"artifact": "identity_bank_sample", "model": client.resolve_model(model), "base": Path(args.base).name,
                 "targets": {k: getattr(args, k) for k in ("n_movies", "n_persons", "n_companies", "n_keywords", "n_titles")}},
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(families)} families")


if __name__ == "__main__":
    main()
