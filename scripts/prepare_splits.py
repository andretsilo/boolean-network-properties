"""
Compute the validation splits once and store them for every run.

Writes `<out>/splits.csv` (one row per train graph: group, fold, test-likeness, edge-shift score
the two holdout flags, family and family fold) and
`<out>/test_likeness.csv`. Takes about a minute on the full dataset.

Usage: python scripts/prepare_splits.py [--data-dir data] [--out artifacts/splits]
"""
import argparse
from pathlib import Path

from bnp import data, fileio


def main(argv: list[str] | None = None) -> None:
    """Build and save the splits, then print a short summary."""
    parser = argparse.ArgumentParser(description="Prepare grouped folds and the two holdouts.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/splits"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--holdout-fraction", type=float, default=0.1)
    parser.add_argument("--shift-edges", type=int, default=20)
    parser.add_argument("--family-distance", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train, test = data.load_dataset(args.data_dir)
    splits, test_scores = data.make_splits(train, test, args.folds, args.holdout_fraction,
                                           args.seed, args.shift_edges, args.family_distance)
    fileio.write(splits, args.out / "splits.csv")
    fileio.write(test_scores, args.out / "test_likeness.csv")

    print(f"duplicate groups: {splits.group.nunique()} for {len(splits)} train graphs")
    for flag, name in (("holdout", "test-like"), ("shift_holdout", "edge-shift")):
        print(f"{name} holdout: {splits[flag].sum()} graphs, "
              f"psi rate {splits.label[splits[flag]].mean():.3f}")
    print(f"both holdouts: {(splits.holdout & splits.shift_holdout).sum()} graphs, "
          f"folded graphs: {(splits.fold >= 0).sum()} (psi rate "
          f"{splits.label[splits.fold >= 0].mean():.3f})")
    print(f"edge-shift score in its holdout: >= {splits.shift_score[splits.shift_holdout].min()}"
          f" (max outside {splits.shift_score[~splits.shift_holdout].max()})")
    print("graphs per fold:", splits.fold.value_counts().sort_index().to_dict())
    sizes = splits.family.value_counts()
    print(f"families (edge distance <= {args.family_distance}): {len(sizes)}, largest "
          f"{sizes.iloc[0]} graphs, median {sizes.median():.0f}")
    print("graphs per family fold:", splits.family_fold.value_counts().sort_index().to_dict())
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
