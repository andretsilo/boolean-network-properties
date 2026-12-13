"""
Blend existing submissions by rank into a new Kaggle file.

Reads `<subs>/<name>/submission.csv` for each input, averages their ranks and, with
`--per-domain`, ranks familiar and unfamiliar test graphs separately (test-likeness above
`--threshold` = unfamiliar). Writes `<subs>/<out-name>/submission.csv` and `blend.json` (inputs and
options, so the file is traceable to the input submissions and their manifests).

Usage:
    python scripts/blend.py --inputs baseline_node_id relational_gnn_full --name blend --per-domain
"""
import argparse
from pathlib import Path

import pandas as pd

from bnp import ensemble, fileio


def main(argv: list[str] | None = None) -> None:
    """Blend the input submissions and save the result."""
    parser = argparse.ArgumentParser(description="Rank-blend submissions.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--per-domain", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--subs", type=Path, default=Path("artifacts/submissions"))
    parser.add_argument("--likeness", type=Path,
                        default=Path("artifacts/splits/test_likeness.csv"))
    args = parser.parse_args(argv)

    subs = [fileio.read(args.subs / name / "submission.csv").sort_values("id")
            for name in args.inputs]
    blended = ensemble.rank_average([sub.Label.to_numpy() for sub in subs])
    if args.per_domain:
        likeness = fileio.read(args.likeness).sort_values("id").test_likeness.to_numpy()
        blended = ensemble.rank_within(blended, likeness > args.threshold)
    out_dir = args.subs / args.name
    fileio.write(pd.DataFrame({"id": subs[0].id.to_numpy(), "Label": blended}),
                 out_dir / "submission.csv")
    fileio.write({"inputs": args.inputs, "per_domain": args.per_domain,
                  "threshold": args.threshold}, out_dir / "blend.json")
    print(f"blended {len(subs)} submissions -> {out_dir / 'submission.csv'}")


if __name__ == "__main__":
    main()
