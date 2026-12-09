"""Integration test: prepare splits -> train a config -> make a submission, via the scripts."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from bnp import fileio

REPO = Path(__file__).resolve().parents[1]


def run_script(name: str, *args: str | Path) -> None:
    """Run a script as the user would, with `src` importable."""
    subprocess.run([sys.executable, REPO / "scripts" / name, *map(str, args)], check=True,
                   env={**os.environ, "PYTHONPATH": str(REPO / "src")})


def test_pipeline(data_dir: Path, tmp_path: Path) -> None:
    """The three scripts chain together and produce a valid, traceable submission."""
    splits_dir, runs_dir, subs_dir = tmp_path / "splits", tmp_path / "runs", tmp_path / "subs"
    config = {"name": "tiny", "seed": 0, "device": "cpu", "use_holdout": True,
              "model": {"name": "baseline_edge_gnn", "hidden_dim": 8},
              "train": {"batch_size": 16, "lr": 0.01, "weight_decay": 0.0, "max_epochs": 2,
                        "patience": 2, "val_fraction": 0.25}}
    config_path = fileio.write(config, tmp_path / "tiny.yaml")

    run_script("prepare_splits.py", "--data-dir", data_dir, "--out", splits_dir, "--folds", 2,
               "--holdout-fraction", 0.2)
    run_script("train.py", "--config", config_path, "--data-dir", data_dir,
               "--splits", splits_dir / "splits.csv", "--out", runs_dir)
    run_script("make_submission.py", "--run", runs_dir / "tiny", "--out", subs_dir)

    run_files = {p.name for p in (runs_dir / "tiny").iterdir()}
    assert run_files == {"config.yaml", "manifest.json", "metrics.json", "oof.csv",
                         "holdout.csv", "test.csv", "history.csv"}
    assert fileio.read(runs_dir / "tiny" / "manifest.json")["commit"]
    result = fileio.read(subs_dir / "tiny" / "submission.csv")
    sample = fileio.read(data_dir / "sample_submission.csv")
    assert list(result.columns) == list(sample.columns)
    pd.testing.assert_series_equal(result.id, sample.id)
    assert result.Label.between(0, 1).all()
    assert (subs_dir / "tiny" / "config.yaml").exists()
