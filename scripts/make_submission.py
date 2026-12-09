"""
Make the Kaggle submission file from a finished run.

Writes `<out>/<run name>/submission.csv` (`id,Label`) next to copies of the run's config, metrics
and manifest, so every uploaded file can be traced back to its code and settings.

Usage: python scripts/make_submission.py --run artifacts/runs/baseline
"""
import argparse
from pathlib import Path

from bnp import fileio, submission


def main(argv: list[str] | None = None) -> None:
    """Convert the run's test predictions and copy its provenance."""
    parser = argparse.ArgumentParser(description="Make a Kaggle submission from a run.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/submissions"))
    args = parser.parse_args(argv)

    out_dir = args.out / args.run.name
    fileio.write(submission.to_submission(fileio.read(args.run / "test.csv")),
                 out_dir / "submission.csv")
    for name in ("config.yaml", "metrics.json", "manifest.json"):
        fileio.write(fileio.read(args.run / name), out_dir / name)
    print(f"submission saved to {out_dir / 'submission.csv'}")


if __name__ == "__main__":
    main()
