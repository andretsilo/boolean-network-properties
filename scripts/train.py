"""
Train one config with cross-validation and save the run.

Writes `<out>/<config name>/`: `config.yaml`, `manifest.json` (git commit, versions, device),
`metrics.json`, `oof.csv`, `holdout.csv` (both holdouts, if used), `test.csv`, `history.csv`
and `models.pt` (the fold models' weights, GNNs only).
Needs the splits from `scripts/prepare_splits.py`. With an `init` key, every fold model starts
from those pretrained weights (`scripts/pretrain.py`). A model named `rule_counts` is not a GNN:
a logistic regression on each gene's rule (`features.rule_counts`), scored with family folds.
A model with `node_features` gets per-gene features (`features.node_features`, cached in
`--features`), standardised over all train and test genes.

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

from bnp import baselines, data, features, fileio, training

REPO = Path(__file__).resolve().parents[1]


def git_state() -> dict:
    """Current commit and whether uncommitted changes exist (so a run can be traced to code)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=False).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def train_rules(train: list, test: list, splits, config: dict) -> dict:
    """Rule-count logistic regression, each graph scored by a model that never saw its family."""
    results = baselines.rule_model_cv(features.rule_counts(train), features.rule_counts(test),
                                      splits.label.to_numpy(), splits.family_fold.to_numpy(),
                                      config["model"]["c"])
    results["metrics"].update(holdout_auroc=None, shift_auroc=None, validation="family")
    return results


def main(argv: list[str] | None = None) -> None:
    """Train the config and save predictions, metrics and provenance."""
    parser = argparse.ArgumentParser(description="Cross-validate one config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--splits", type=Path, default=Path("artifacts/splits/splits.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--features", type=Path,
                        default=Path("artifacts/features/node_features.pt"))
    args = parser.parse_args(argv)

    config = fileio.read(args.config)
    device = training.resolve_device(config["device"])
    print(f"run {config['name']} on {device}")
    train, test = data.load_dataset(args.data_dir)
    splits = fileio.read(args.splits)
    if config["model"].get("node_features"):
        features.attach_node_features(train + test, args.features)
    if config["model"]["name"] == "rule_counts":
        results = train_rules(train, test, splits, config)
    else:
        init_state = fileio.read(config["init"]) if "init" in config else None  # pretrained
        results = training.run_cv(train, test, splits, config, device, init_state)

    run_dir = args.out / config["name"]
    fileio.write(config, run_dir / "config.yaml")
    fileio.write({**git_state(), "timestamp": datetime.now().isoformat(timespec="seconds"),
                  "device": str(device), "python": platform.python_version(),
                  "torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
                  "sklearn": sklearn.__version__}, run_dir / "manifest.json")
    fileio.write(results["metrics"], run_dir / "metrics.json")
    for name in ("oof", "test", "history"):
        if name in results:
            fileio.write(results[name], run_dir / f"{name}.csv")
    if "models" in results:
        fileio.write(results["models"], run_dir / "models.pt")
    if len(results.get("holdout", [])):
        fileio.write(results["holdout"], run_dir / "holdout.csv")

    metrics = results["metrics"]
    print(f"{metrics['validation']} CV AUROC {metrics['mean_auroc']:.4f} "
          f"+- {metrics['std_auroc']:.4f} (oof {metrics['oof_auroc']:.4f})")
    print(f"test-like holdout AUROC {metrics['holdout_auroc']}, "
          f"edge-shift holdout AUROC {metrics['shift_auroc']}")
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
