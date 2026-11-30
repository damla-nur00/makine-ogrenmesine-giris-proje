"""Freeze a participant-level 2-test / seven (12-train, 2-validation) split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


TEST = {"p05", "p12"}
DEV = {f"p{i:02d}" for i in range(1,17)} - TEST
OUTPUT = Path(__file__).resolve().parent.parent / "outputs"


def create_split(data: pd.DataFrame) -> dict:
    if set(data["participant"]) != DEV:
        raise ValueError("Expected exactly the 14 development participants; no test rows allowed")
    labeled = data.dropna(subset=["fatigue"])
    if not labeled["fatigue"].between(1,5).all():
        raise ValueError("Invalid fatigue score")
    summary = labeled.groupby("participant")["fatigue"].agg(days="count")
    if set(summary.index) != DEV:
        raise ValueError("Every development participant must have valid labels")
    test_pair = sorted(TEST)
    development = sorted(DEV)
    # Deterministic, exactly two participants per fold; distribute large groups.
    ordered = sorted(development, key=lambda p: (-int(summary.at[p, "days"]), p))
    pairs = [[ordered[i], ordered[-i - 1]] for i in range(7)]
    folds = [
        {"fold": i + 1, "train": sorted(set(development) - set(pair)), "validation": sorted(pair)}
        for i, pair in enumerate(pairs)
    ]
    result = {
        "schema_version": 1,
        "high_fatigue_threshold": 2,
        "selection": "existing test identities retained; folds balanced by development label counts only",
        "test": list(test_pair),
        "development": development,
        "folds": folds,
    }
    validate_split(result)
    return result


def validate_split(split: dict) -> None:
    test, development = set(split["test"]), set(split["development"])
    if test != TEST or development != DEV:
        raise ValueError("Split must have 2 distinct test and 14 distinct development participants")
    if len(split["folds"]) != 7:
        raise ValueError("Expected seven folds")
    seen = []
    for fold in split["folds"]:
        training, validation = set(fold["train"]), set(fold["validation"])
        if len(training) != 12 or len(validation) != 2 or training & validation:
            raise ValueError("Every fold must be exactly 12 train / 2 validation")
        if training | validation != development:
            raise ValueError("Fold is inconsistent with development participants")
        seen.extend(validation)
    if sorted(seen) != sorted(development):
        raise ValueError("Each development participant must be validated once")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=OUTPUT / "fatigue_daily.csv")
    parser.add_argument("--out", type=Path, default=OUTPUT / "split.json")
    args = parser.parse_args()
    if args.out.exists():
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        validate_split(existing)
        print(f"Existing sealed split validated; not overwritten: {args.out}")
        return
    data = pd.read_csv(args.features)
    result = create_split(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Sealed {len(result['test'])} test participants and seven 12/2 folds: {args.out}")


if __name__ == "__main__":
    main()
