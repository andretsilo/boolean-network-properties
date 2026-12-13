"""
Train one config with cross-validation and save the run.

Writes `<out>/<config name>/`: `config.yaml`, `manifest.json` (git commit, versions, device),
`metrics.json`, `oof.csv`, `holdout.csv` (both holdouts, if used), `test.csv` and `history.csv`.
Needs the splits from `scripts/prepare_splits.py`.

Usage: python scripts/train.py --config configs/baseline.yaml
"""
import argparse
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import sklearn
import torch
import torch_geometric

from bnp import data, fileio, training

REPO = Path(__file__).resolve().parents[1]


def git_state() -> dict:
    """Current commit and whether uncommitted changes exist (so a run can be traced to code)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=False).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def main(argv: list[str] | None = None) -> None:
    """Train the config and save predictions, metrics and provenance."""
    parser = argparse.ArgumentParser(description="Cross-validate one config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--splits", type=Path, default=Path("artifacts/splits/splits.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/runs"))
    args = parser.parse_args(argv)

    config = fileio.read(args.config)
    device = training.resolve_device(config["device"])
    print(f"run {config['name']} on {device}")
    train, test = data.load_dataset(args.data_dir)
    results = training.run_cv(train, test, fileio.read(args.splits), config, device)

    run_dir = args.out / config["name"]
    fileio.write(config, run_dir / "config.yaml")
    fileio.write({**git_state(), "timestamp": datetime.now().isoformat(timespec="seconds"),
                  "device": str(device), "python": platform.python_version(),
                  "torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
                  "sklearn": sklearn.__version__}, run_dir / "manifest.json")
    fileio.write(results["metrics"], run_dir / "metrics.json")
    for name in ("oof", "test", "history"):
        fileio.write(results[name], run_dir / f"{name}.csv")
    if len(results["holdout"]):
        fileio.write(results["holdout"], run_dir / "holdout.csv")

    metrics = results["metrics"]
    print(f"{metrics['validation']} CV AUROC {metrics['mean_auroc']:.4f} "
          f"+- {metrics['std_auroc']:.4f} (oof {metrics['oof_auroc']:.4f})")
    print(f"test-like holdout AUROC {metrics['holdout_auroc']}, "
          f"edge-shift holdout AUROC {metrics['shift_auroc']}")
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
