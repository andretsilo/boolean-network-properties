"""
Compute the validation splits once and store them for every run.

Writes `<out>/splits.csv` (one row per train graph: group, fold, test-likeness, holdout) and
`<out>/test_likeness.csv`. Takes about a minute on the full dataset.

Usage: python scripts/prepare_splits.py [--data-dir data] [--out artifacts/splits]
"""
import argparse
from pathlib import Path

from bnp import data, fileio


def main(argv: list[str] | None = None) -> None:
    """Build and save the splits, then print a short summary."""
    parser = argparse.ArgumentParser(description="Prepare grouped folds and test-like holdout.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/splits"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--holdout-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train, test = data.load_dataset(args.data_dir)
    splits, test_scores = data.make_splits(train, test, args.folds, args.holdout_fraction,
                                           args.seed)
    fileio.write(splits, args.out / "splits.csv")
    fileio.write(test_scores, args.out / "test_likeness.csv")

    print(f"duplicate groups: {splits.group.nunique()} for {len(splits)} train graphs")
    rate_holdout = splits.label[splits.holdout].mean()
    rate_rest = splits.label[~splits.holdout].mean()
    print(f"holdout: {splits.holdout.sum()} graphs, "
          f"psi rate {rate_holdout:.3f} (rest {rate_rest:.3f})")
    print("graphs per fold:", splits.fold.value_counts().sort_index().to_dict())
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
